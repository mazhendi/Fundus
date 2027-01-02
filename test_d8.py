"""Offline tests of D8 supervision and the matched D6/D7/D8 comparison."""

import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import torch

from model import build_model, model_from_plan, restore_weights, training_loss
from plan_b import arguments
from run_d7 import COHORTS, DATASETS, EXTRA, compare, prepare
from test_d6 import TinySpatial


class D8Tests(unittest.TestCase):
    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_four_heads_and_shared_initialization(self):
        torch.manual_seed(292)
        base = build_model("anatodino_b", backbone="d7")
        torch.manual_seed(292)
        plan = {"model": "anatodino_b", "backbone": "d8", "modules": "none"}
        with patch("anatodino.DinoB14", side_effect=AssertionError("No DINO")):
            net = model_from_plan(plan)
        self.assertEqual(
            set(net._modules), {"spatial", "up", "decoders", "heads", "refine"}
        )
        self.assertEqual(len(net.heads), 4)
        shared = base.state_dict()
        for key, val in net.state_dict().items():
            if not key.startswith(("heads.0.", "refine.")):
                self.assertTrue(torch.equal(val, shared[key]), key)
        self.assertEqual(
            sum(p.numel() for p in net.parameters())
            - sum(p.numel() for p in base.parameters()),
            27712,
        )
        seen = []
        for h in net.heads:
            h.register_forward_pre_hook(
                lambda _, args: seen.append(tuple(args[0].shape[1:]))
            )
        x = torch.rand(2, 3, 64, 96)
        logits = net.train()(x)
        self.assertEqual(seen, [(32, 32, 48), (128, 8, 12), (256, 4, 6), (512, 2, 3)])
        self.assertEqual(len(logits), 4)
        self.assertTrue(all(tuple(z.shape) == (2, 2, 64, 96) for z in logits))
        flags = torch.tensor([[False, True], [True, True]])
        training_loss(
            logits, torch.rand_like(logits[0]), flags, [8, 4, 2, 1]
        ).backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
        seen.clear()
        with torch.no_grad():
            pred = net.eval()(x)
            self.assertEqual(seen, [(32, 32, 48)])
            torch.testing.assert_close(pred, logits[0])
            restored = model_from_plan(plan)
            restore_weights(
                restored, {"plan": plan, "model": net.state_dict()}, "imagenet"
            )
            torch.testing.assert_close(restored.eval()(x), pred)
            self.assertEqual(net(x[:, :, :63, :95]).shape, (2, 2, 63, 95))

    def test_d8_controls(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", "D8"]
        a = arguments(opts)
        self.assertEqual((a.modules, a.weights, a.lr), ("none", "imagenet", 2e-4))
        with self.assertRaises(ValueError):
            build_model("anatodino_b", backbone="d8", modules="a")
        for bad in (
            ["--modules", "abc"],
            ["--weights", "random"],
            ["--weights", "dinov2"],
        ):
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                arguments(opts + bad)

    def test_requires_completed_d7(self):
        with (
            patch("run_d7.job_for") as jobs,
            patch("run_d7.check_pair"),
            patch("run_d7.check_baseline"),
            patch("run_d7.checkpoint"),
            patch("run_d7.inspect_run", side_effect=[("reuse", []), ("new", [])]),
        ):
            jobs.side_effect = lambda root, out, ds, seed, code: Mock(
                code=code, label=code, plan=MagicMock()
            )
            with self.assertRaisesRegex(ValueError, "Missing completed D7"):
                prepare(Path("root"), Path("out"), "d8")

    def test_delta_vs_both_controls(self):
        rows = []
        for ds in DATASETS:
            for model in COHORTS["d8"]:
                gain = {"d6": 0, "d7": 0.002, "d8": 0.01 if ds == "origa" else -0.004}[
                    model
                ]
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
        for incomplete in [rows[:-1], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                compare(incomplete, "d8")
        macro = compare(rows[::-1], "d8")[-1]
        self.assertAlmostEqual(macro["d8_minus_d6_oc_dice_pp"], 0.3)
        self.assertAlmostEqual(macro["d8_minus_d7_mean_dice_pp"], 0.05)
        self.assertAlmostEqual(macro["d8_minus_d7_oc_assd"], -0.001)
