"""Offline regression tests for the D2-D5 screening protocol."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from anatodino import SCREENS
from dino_b14 import SHA256, Attention, QVLoRA
from model import build_model, checkpoint_weights, restore_weights, training_loss
from plan_b import arguments
from plan_data import build_plan
from run_backbones import report_row


class TinyBlock(nn.Module):
    """Exercise all 12 positions without allocating 12 large transformer blocks."""

    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.lora = None
        self.bias = nn.Parameter(torch.zeros(768))

    def forward(self, x):
        if self.attn.lora is not None:
            dq, dv = self.attn.lora(x)
            x = x + dq + dv
        return x + self.bias


class ScreenTests(unittest.TestCase):
    def test_cli_and_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in ("image", "mask"):
                folder = root / "origa" / "ROIs" / kind
                folder.mkdir(parents=True)
                for i in range(9):
                    Image.new("L", (32, 32)).save(folder / f"{i}.png")
            base = [tmp, "--model", "anatodino_b", "--dataset", "origa", "--out", tmp]
            ref = build_plan(arguments(base + ["--modules", "none"]))
            paths = {ref.directory}
            for d in SCREENS:
                a = arguments(base + ["--backbone", d.upper()])
                p = build_plan(a)
                self.assertEqual(p.manifest(root), ref.manifest(root))
                self.assertEqual(p.settings["modules"], "none")
                self.assertEqual(p.settings["backbone"], d)
                self.assertEqual(p.settings["head_weights"], [8, 4, 2, 1])
                paths.add(p.directory)
            self.assertEqual(len(paths), 5)
            for opts in (
                base + ["--modules", "b"],
                base + ["--weights", "random"],
                [tmp],
            ):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    arguments(opts + ["--backbone", "d2"])

    def test_lora_zero_initialization(self):
        attn = Attention().requires_grad_(False)
        x = torch.randn(2, 9, 768)
        ref = attn(x)
        attn.lora = QVLoRA()
        out = attn(x)
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        out.square().mean().backward()
        for path in (attn.lora.q, attn.lora.v):
            self.assertGreater(path[1].weight.grad.abs().sum(), 0)
        self.assertIsNone(attn.qkv.weight.grad)

    @patch("dino_b14.Block", TinyBlock)
    def test_gradients_and_compact_restore(self):
        for code in ("d2", "d3"):
            with self.subTest(code=code):
                torch.manual_seed(292)
                net = build_model("anatodino_b", backbone=code).train()
                self.assertTrue(all(f.adapter is None for f in net.fuse))
                self.assertIsInstance(net.b, nn.Identity)
                self.assertIsNone(net.c)
                for i, block in enumerate(net.encoder.blocks):
                    for key, param in block.named_parameters():
                        self.assertEqual(
                            param.requires_grad,
                            ".lora." in key if code == "d2" else i >= 9,
                        )
                x = torch.randn(2, 3, 64, 64)
                logits = net(x)
                flags = torch.tensor([[False, True], [True, False]])
                loss = training_loss(
                    logits, torch.rand_like(logits[0]), flags, [8, 4, 2, 1]
                )
                loss.backward()
                for name, param in net.named_parameters():
                    self.assertEqual(param.grad is not None, param.requires_grad, name)
                torch.optim.SGD(net.parameters(), lr=0.01).step()
                plan = {"frozen_encoder_sha256": SHA256}
                state = checkpoint_weights(net, plan)
                saved = {k for k in state if k.startswith("encoder.")}
                self.assertEqual(len(saved), 48 if code == "d2" else 3)
                update = next(iter(saved))
                ck = {"model": state, "plan": plan}
                torch.manual_seed(292)
                copy = build_model("anatodino_b", backbone=code)
                with patch.object(copy.encoder, "load_pretrained"):
                    restore_weights(copy, ck, "dinov2")
                    with torch.no_grad():
                        torch.testing.assert_close(
                            net.eval()(x), copy.eval()(x), atol=0, rtol=0
                        )
                    state.pop(update)
                    with self.assertRaises(ValueError):
                        restore_weights(copy, ck, "dinov2")

    @patch("dino_b14.Block", TinyBlock)
    def test_spatial_branches(self):
        from spatial_backbones import ResNet18

        class FakeMiT(ResNet18):
            channels = (64, 128, 320, 512)

            def __init__(self):
                nn.Module.__init__(self)
                self.layers = nn.ModuleList(
                    nn.Conv2d(3, c, 1, stride=4 << i)
                    for i, c in enumerate(self.channels)
                )

            def forward(self, x):
                return [m(x) for m in self.layers]

        with patch("spatial_backbones.MiTSpatial", FakeMiT):
            for code in ("d4", "d5"):
                net = build_model("anatodino_b", backbone=code).train()
                self.assertFalse(hasattr(net, "stem"))
                self.assertFalse(any(p.requires_grad for p in net.encoder.parameters()))
                self.assertTrue(all(p.requires_grad for p in net.spatial.parameters()))
                logits = net(torch.rand(2, 3, 64, 64))
                self.assertEqual(len(logits), 4)
                self.assertTrue(all(z.shape == (2, 2, 64, 64) for z in logits))
                sum(z.mean() for z in logits).backward()
                self.assertTrue(
                    all(p.grad is not None for p in net.spatial.parameters())
                )

    def test_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = SimpleNamespace(
                directory=root, settings={"epochs": 1, "backbone": "d4"}
            )
            ref = {"epoch": 1, "oc_dice": 0.8, "od_dice": 0.9, "mean_dice": 0.85}
            (root / "run.json").write_text(
                json.dumps({"config": {"parameters": {"trainable": 10}}})
            )
            data = dict(ref, train_val_seconds=2, cuda_peak_allocated_mib=9)
            (root / "history.json").write_text(json.dumps([data]))
            result = report_row(p, [ref, dict(ref, oc_dice=0.81)])
            self.assertEqual(result["modules"], "none")
            self.assertEqual(result["backbone"], "d4")
            self.assertEqual(result["delta_vs_d0_mean_dice_pp"], 0)
            self.assertAlmostEqual(result["delta_vs_d1_oc_dice_pp"], -1)
