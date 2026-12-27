"""D9 RGB skip, four-head supervision, and matched D6/D7/D8 controls."""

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


class D9Tests(unittest.TestCase):
    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_rgb_skip_and_d8_initialization(self):
        torch.manual_seed(292)
        base = build_model("anatodino_b", backbone="d8")
        torch.manual_seed(292)
        net = build_model("anatodino_b", backbone="d9")
        self.assertIsNone(net.encoder)
        self.assertEqual(
            sum(p.numel() for p in net.parameters())
            - sum(p.numel() for p in base.parameters()),
            7408,
        )
        shared = net.state_dict()
        for name, expected in base.state_dict().items():
            value = shared[name]
            if name == "refine.0.0.weight":
                self.assertEqual(value.shape, (32, 80, 3, 3))
                value = value[:, :64]
            self.assertTrue(torch.equal(value, expected), name)
        x = torch.rand(2, 3, 63, 95)
        inputs = []
        net.refine.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        with torch.no_grad():
            output = net.eval()(x)
            self.assertEqual(output.shape, (2, 2, 63, 95))
            self.assertEqual(inputs[0].shape, (2, 80, 32, 48))
            torch.testing.assert_close(inputs[0][:, 64:], net.stem(x))
            # Removing the new RGB contribution must recover the D8 forward.
            net.refine[0][0].weight[:, 64:].zero_()
            pred = net(x)
            self.assertFalse(torch.allclose(output, pred))
            torch.testing.assert_close(pred, base.eval()(x), atol=1e-5, rtol=1e-4)

    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_supervision_gradients_and_reload(self):
        plan = {"model": "anatodino_b", "backbone": "d9", "modules": "none"}
        net = model_from_plan(plan)
        seen = []
        for head in net.heads:
            head.register_forward_pre_hook(
                lambda _, args: seen.append(tuple(args[0].shape[1:]))
            )
        x = torch.rand(2, 3, 64, 96)
        outputs = net.train()(x)
        self.assertEqual(seen, [(32, 32, 48), (128, 8, 12), (256, 4, 6), (512, 2, 3)])
        self.assertEqual(len(outputs), 4)
        self.assertTrue(all(y.shape == (2, 2, 64, 96) for y in outputs))
        flags = torch.tensor([[False, True], [True, True]])
        loss = training_loss(outputs, torch.rand_like(outputs[0]), flags, [8, 4, 2, 1])
        loss.backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
        self.assertGreater(net.stem[0][0].weight.grad.abs().sum().item(), 0)
        seen.clear()
        with torch.no_grad():
            pred = net.eval()(x)
            self.assertEqual(seen, [(32, 32, 48)])
            torch.testing.assert_close(pred, outputs[0])
            restored = model_from_plan(plan)
            restore_weights(
                restored, {"plan": plan, "model": net.state_dict()}, "imagenet"
            )
            torch.testing.assert_close(restored.eval()(x), pred)

    def test_d9_protocol(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", "D9"]
        a = arguments(opts)
        self.assertEqual(
            (a.modules, a.weights, a.lr, a.test), ("none", "imagenet", 2e-4, False)
        )
        with self.assertRaises(ValueError):
            build_model("anatodino_b", backbone="d9", modules="abc")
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

    def test_queue_requires_all_three_controls(self):
        self.assertEqual(COHORTS["d9"], ("d6", "d7", "d8", "d9"))
        with (
            patch("run_d7.job_for") as jobs,
            patch("run_d7.check_pair"),
            patch("run_d7.check_baseline"),
            patch("run_d7.checkpoint"),
            patch("run_d7.inspect_run") as inspect,
            contextlib.redirect_stdout(io.StringIO()) as log,
        ):
            jobs.side_effect = lambda root, out, ds, seed, code: Mock(
                code=code, label=code, plan=MagicMock()
            )
            inspect.side_effect = lambda j: ("new" if j.code == "d9" else "reuse", [])
            queue = prepare(Path("root"), Path("out"), "d9")
            self.assertEqual(len(queue), 8)
            self.assertIn("Queue: {'reuse': 6, 'new': 2}", log.getvalue())
            for code in ("d6", "d7", "d8"):
                inspect.side_effect = lambda j, missing=code: (
                    "new" if j.code == missing else "reuse",
                    [],
                )
                with self.assertRaisesRegex(
                    ValueError, "Missing completed " + code.upper()
                ):
                    prepare(Path("root"), Path("out"), "d9")

    def test_macro_and_deltas(self):
        rows = []
        for ds in DATASETS:
            for i, m in enumerate(COHORTS["d9"]):
                gain = i * (0.001 if ds == "g1020" else 0.003)
                rows.append(
                    dict(
                        dataset=ds,
                        model=m,
                        oc_dice=0.86 + gain,
                        od_dice=0.97,
                        mean_dice=0.915 + gain / 2,
                        **dict.fromkeys(EXTRA, 1 - gain),
                    )
                )
        for bad in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                compare(bad, "d9")
        macro = compare(rows[::-1], "d9")[-1]
        for i, model in enumerate(("d6", "d7", "d8")):
            prefix = f"d9_minus_{model}_"
            self.assertAlmostEqual(macro[prefix + "oc_dice_pp"], (3 - i) * 0.2)
            self.assertAlmostEqual(macro[prefix + "mean_dice_pp"], (3 - i) * 0.1)
            self.assertAlmostEqual(macro[prefix + "oc_assd"], -(3 - i) * 0.002)
