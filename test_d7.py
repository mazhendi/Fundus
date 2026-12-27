"""Offline checks for the D7 decoder, protocols and D7-minus-D6 reports."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from model import build_model, model_from_plan, restore_weights, training_loss
from plan_b import arguments
from run_d6 import job_for
from run_d7 import DATASETS, EXTRA, check_pair, compare
from test_d6 import TinySpatial


class D7Tests(unittest.TestCase):
    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_plain_u(self):
        plan = {"model": "anatodino_b", "modules": "none", "backbone": "d7"}
        with patch("anatodino.DinoB14", side_effect=AssertionError("No DINO")):
            net = model_from_plan(plan)
        self.assertIsNone(net.encoder)
        self.assertEqual(set(net._modules), {"spatial", "up", "decoders", "heads"})
        self.assertTrue(all(p.requires_grad for p in net.parameters()))
        self.assertEqual([h.in_channels for h in net.heads], [64, 128, 256, 512])
        self.assertEqual(
            [(u.in_channels, u.out_channels, u.kernel_size) for u in net.up],
            [(128, 64, (1, 1)), (256, 128, (1, 1)), (512, 256, (1, 1))],
        )
        for block, cin, width in zip(
            net.decoders, (128, 256, 576, 512), (64, 128, 256, 512)
        ):
            self.assertEqual(len(block), 2)
            for unit, inc in zip(block, (cin, width)):
                self.assertEqual(
                    (unit[0].in_channels, unit[0].out_channels, unit[0].kernel_size),
                    (inc, width, (3, 3)),
                )
                self.assertIsInstance(unit[1], nn.GroupNorm)
                self.assertIsInstance(unit[2], nn.SiLU)
        x = torch.rand(2, 3, 64, 96)
        seen = []
        hooks = [
            h.register_forward_hook(
                lambda m, args, y: seen.append(tuple(args[0].shape[1:]))
            )
            for h in net.heads
        ]
        logits = net.train()(x)
        self.assertEqual(seen, [(64, 16, 24), (128, 8, 12), (256, 4, 6), (512, 2, 3)])
        self.assertEqual(len(logits), 4)
        self.assertTrue(all(tuple(z.shape) == (2, 2, 64, 96) for z in logits))
        valid = torch.tensor([[False, True], [True, True]])
        objective = training_loss(
            logits, torch.rand_like(logits[0]), valid, [8, 4, 2, 1]
        )
        objective.backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        seen.clear()
        with torch.no_grad():
            pred = net.eval()(x)
            self.assertEqual(seen, [(64, 16, 24)])
            torch.testing.assert_close(pred, logits[0])
            copy = model_from_plan(plan)
            restore_weights(copy, {"model": net.state_dict(), "plan": plan}, "imagenet")
            torch.testing.assert_close(copy.eval()(x), pred)
        for hook in hooks:
            hook.remove()

    def test_no_abc_or_alternative_initialization(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", "D7"]
        a = arguments(opts)
        self.assertEqual((a.weights, a.modules, a.lr), ("imagenet", "none", 2e-4))
        with self.assertRaises(ValueError):
            build_model("anatodino_b", backbone="d7", modules="abc")
        for bad in (
            ["--modules", "b"],
            ["--weights", "random"],
            ["--weights", "dinov2"],
        ):
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                arguments(opts + bad)

    def test_plan_and_pair_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "six.json").write_text(
                json.dumps({"crop": "test", "usable": {"origa": 12}})
            )
            for part in ("image", "mask"):
                directory = root / "origa" / "ROIs" / part
                directory.mkdir(parents=True)
                for i in range(12):
                    Image.new("L", (32, 32)).save(directory / f"{i}.png")
            d6, d7 = [
                job_for(root, root / "out", "origa", 292, name) for name in ("d6", "d7")
            ]
            self.assertEqual(d7.plan.settings["head_weights"], [8, 4, 2, 1])
            self.assertEqual(d7.plan.settings["modules"], "none")
            self.assertFalse(d7.args.test)
            self.assertNotEqual(d6.plan.directory, d7.plan.directory)
            # Standard six-image collections are not valid historical controls.
            with self.assertRaises(ValueError):
                check_pair(d6, d7)
            for job in (d6, d7):
                job.plan.settings["protocol"] = "B1-full4475"
            check_pair(d6, d7)
            d7.args.seed += 1
            with self.assertRaises(ValueError):
                check_pair(d6, d7)
            d7.args.seed -= 1
            d7.plan.train.reverse()
            with self.assertRaises(ValueError):
                check_pair(d6, d7)

    def test_equal_weight_macro_and_units(self):
        rows = []
        for ds in DATASETS:
            for model in ["d6", "d7"]:
                gain = 0 if model == "d6" else (0.01 if ds == "origa" else -0.004)
                rows.append(
                    {
                        "dataset": ds,
                        "model": model,
                        "oc_dice": 0.87 + gain,
                        "od_dice": 0.97,
                        "mean_dice": 0.92 + gain / 2,
                        **dict.fromkeys(EXTRA, 1 - gain),
                    }
                )
        with self.assertRaises(ValueError):
            compare(rows[:-1])
        macro = compare(rows[::-1])[-1]
        self.assertAlmostEqual(macro["delta_oc_dice_pp"], 0.3)
        self.assertAlmostEqual(macro["delta_mean_dice_pp"], 0.15)
        self.assertAlmostEqual(macro["delta_oc_assd"], -0.003)
