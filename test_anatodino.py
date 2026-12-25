"""CPU-only, offline tests for AnatoDINO and the eight Plan B variants."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from anatodino import UBR, VARIANTS, sample
from dino_b14 import verified_path
from evaluate import evaluate, predict
from model import build_model, model_from_plan, restore_weights, training_loss
from plan_b import arguments, check_baseline
from plan_data import build_plan
from train import fit


class SmallEncoder(nn.Module):
    """Cheap substitute with the real output contract for offline tests only."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(3, 768, 1)

    def forward(self, x):
        assert x.shape[-2:] == (280, 280)
        t = self.layer(F.adaptive_avg_pool2d(x, 20))
        return [t + i for i in range(4)]

    def load_pretrained(self, weights):
        with torch.no_grad():
            for p in self.parameters():
                p.fill_(0.1)


class Modules(unittest.TestCase):
    def test_grid(self):
        x = torch.randn(2, 8, 5, 7)
        offsets = torch.zeros(2, 4, 9, 11, requires_grad=True)
        output = sample(x, offsets)
        target = F.interpolate(x, (9, 11), mode="bilinear", align_corners=False)
        for i in range(2):
            torch.testing.assert_close(output[..., i], target, atol=1e-5, rtol=1e-5)
        output.square().mean().backward()
        self.assertGreater(offsets.grad.abs().sum(), 0)

    def test_uncertainty(self):
        logits = torch.tensor([[[[-100.0, 0.0, 100.0]], [[0.0, 100.0, -100.0]]]])
        torch.testing.assert_close(
            UBR.uncertainty(logits, (1, 3)), torch.tensor([[[[1.0, 1.0, 0.0]]]])
        )
        d = torch.randn(2, 64, 6, 6)
        out = UBR()(d, torch.randn(2, 32, 6, 6), torch.full((2, 2, 3, 3), 100.0))
        torch.testing.assert_close(out, d)

    @patch("anatodino.DinoB14", SmallEncoder)
    def test_all_variants(self):
        x = torch.randn(2, 3, 64, 64)
        y = torch.rand(2, 2, 64, 64).round()
        valid = torch.tensor([[True, False], [False, True]])
        shared = {}
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(292)
                net = build_model("anatodino_b", modules=variant).train()
                self.assertFalse(net.encoder.training)
                self.assertFalse(any(p.requires_grad for p in net.encoder.parameters()))
                self.assertEqual(
                    [f.adapter is not None for f in net.fuse], ["a" in variant] * 4
                )
                self.assertEqual(not isinstance(net.b, nn.Identity), "b" in variant)
                self.assertEqual(net.c is not None, "c" in variant)
                for name, p in net.named_parameters():
                    if name in shared:
                        self.assertTrue(torch.equal(p, shared[name]), name)
                    else:
                        shared[name] = p.detach().clone()
                heads = net(x)
                self.assertEqual(len(heads), 4)
                self.assertTrue(all(z.shape == y.shape for z in heads))
                obj = training_loss(heads, y, valid, [8, 4, 2, 1])
                obj.backward()
                for name, p in net.named_parameters():
                    if name.startswith("encoder."):
                        self.assertIsNone(p.grad)
                    else:
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(p.grad.isfinite().all(), name)
                if "a" in variant:
                    self.assertGreater(
                        net.fuse[0].adapter.offset.weight.grad.abs().sum(), 0
                    )
                if "b" in variant:
                    for q in (net.b.disc, net.b.cup):
                        self.assertGreater(q.grad.abs().sum(), 0)
                if "c" in variant:
                    self.assertGreater(net.c.offset.weight.grad.abs().sum(), 0)
                with torch.no_grad():
                    torch.testing.assert_close(net.eval()(x), heads[0])

    def test_invalid_options(self):
        for opts in (
            ["--modules", "a"],
            ["--model", "anatodino_b", "--modules", "aaa"],
            ["--model", "anatodino_b", "--weights", "imagenet"],
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                arguments(["data", *opts])
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "wrong.pth"
            bad.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                verified_path(bad)


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for kind in ("image", "mask"):
            dest = self.root / "origa" / "ROIs" / kind
            dest.mkdir(parents=True)
            for i in range(9):
                image = Image.new("L", (64, 64), 255)
                image.paste(128, (8, 8, 56, 56))
                image.paste(0, (20, 20, 44, 44))
                image.save(dest / f"{i}.png")
        self.opts = [
            str(self.root),
            "--dataset",
            "origa",
            "--out",
            str(self.root / "out"),
            "--workers",
            "0",
            "--size",
            "64",
            "--batch",
            "3",
            "--epochs",
            "1",
        ]
        self.v2 = self.opts + ["--model", "anatodino_b"]

    def test_split_and_run_guard(self):
        ref = arguments(self.opts)
        base = build_plan(ref)
        config = {
            k: getattr(ref, k)
            for k in ("size", "batch", "sampler", "weights", "eval_size", "seed", "lr")
        }
        config["plan"] = base.settings
        base.directory.mkdir(parents=True)
        (base.directory / "run.json").write_text(
            json.dumps({"config": config, "manifest": base.manifest(self.root)})
        )
        folders = {base.directory}
        for variant in VARIANTS:
            a = arguments(self.v2 + ["--modules", variant.upper(), "--check-baseline"])
            p = build_plan(a)
            check_baseline(a, p)
            self.assertEqual(p.settings["modules"], variant)
            self.assertEqual(p.settings["head_weights"], [8, 4, 2, 1])
            folders.add(p.directory)
            p.train.reverse()
            with self.assertRaises(ValueError):
                check_baseline(a, p)
        self.assertEqual(len(folders), 9)

    @patch("anatodino.DinoB14", SmallEncoder)
    def test_compact_checkpoint_resume_and_prediction(self):
        a = arguments(self.v2 + ["--modules", "ac"])
        plan = build_plan(a)
        path = fit(a, "cpu", plan=plan)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.assertFalse(any(k.startswith("encoder.") for k in ck["model"]))
        self.assertEqual(ck["plan"]["modules"], "ac")
        a.resume = True
        self.assertEqual(fit(a, "cpu", plan=plan), path)
        self.assertFalse((path.parent / "best-test").exists())
        model = model_from_plan(ck["plan"]).eval()
        restore_weights(model, ck, a.weights)
        masks = predict(model, torch.randn(1, 3, 64, 64), 64, plan)
        self.assertFalse((masks[:, 0] & ~masks[:, 1]).any())
        # Evaluation uses only the artificial masks created in this temporary directory.
        evaluate(a, path, "cpu", plan=plan)
        wrong = build_plan(arguments(self.v2))
        with self.assertRaises(ValueError):
            evaluate(a, path, "cpu", plan=wrong)
        ck["plan"]["frozen_encoder_sha256"] = "changed"
        with self.assertRaises(ValueError):
            restore_weights(model, ck, a.weights)


class Queue(unittest.TestCase):
    def test_report(self):
        from run_anatodino import row, write_summary

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "run.json").write_text(
                json.dumps({"config": {"parameters": {"total": 10, "trainable": 2}}})
            )
            stats = {
                "epoch": 1,
                "oc_dice": 0.81,
                "od_dice": 0.95,
                "mean_dice": 0.88,
                "cuda_peak_allocated_mib": 111,
                "train_val_seconds": 4.2,
            }
            (path / "history.json").write_text(json.dumps([stats]))
            baseline = dict(stats, oc_dice=0.79)
            a = row(path, "abc", 1, baseline)
            self.assertAlmostEqual(a["delta_vs_mit_oc_dice_pp"], 2.0)
            b = dict(a, modules="none", oc_dice=0.8)
            write_summary(path, "rim", [a, b])
            self.assertAlmostEqual(a["delta_vs_none_oc_dice_pp"], 1.0)
            self.assertEqual(b["delta_vs_none_oc_dice_pp"], 0)
            self.assertTrue((path / "rim-split1337-seed292.csv").exists())
