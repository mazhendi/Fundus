"""Offline tests for D7 ASHS, including masks with absent annotations."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from d7_ashs import NEW, _nested, ashs_loss, protocol, soft_loss, target
from model import model_from_plan
from plan_b import arguments
from run_d6 import job_for
from run_d7_ashs import EXTRA, incremental, prepare, variant_job
from test_d6 import TinySpatial


class Targets(unittest.TestCase):
    def test_same_area_different_alignment(self):
        y = torch.zeros(2, 2, 64, 64)
        y[0, :, 16:32, 16:32] = 1
        y[1, :, 24:40, 24:40] = 1
        valid = torch.ones(2, 2, dtype=torch.bool)
        q, a1 = target(y, valid, (4, 4), protocol("e1"))
        self.assertEqual(q[0, 0, 1, 1].item(), 1)
        self.assertEqual(q[1, 0, 1, 1].item(), 0.25)
        self.assertTrue((a1 == 1).all())
        _, a2 = target(y, valid, (4, 4), protocol("e2"))
        self.assertTrue((a2 == 0.5).all())
        _, a3 = target(y, valid, (4, 4), protocol("e3"))
        _, fine = target(y, valid, (8, 8), protocol("e3"))
        torch.testing.assert_close(a3[0], a3[1])
        self.assertTrue((fine > a3).all())
        _, a4 = target(y, valid, (4, 4), protocol("e4"))
        torch.testing.assert_close(a4[0], a3[0])
        self.assertTrue((a4[1] < a4[0]).all())

    def test_mass_empty_tiny_full_and_partial(self):
        y = torch.zeros(5, 2, 64, 96)
        y[1, :, 0, 0] = 1
        y[2] = 1
        y[3, 0, :9, :31] = 1
        y[3, 1, :35, :70] = 1
        y[4, :, 8:40, 9:52] = 1
        valid = torch.ones(5, 2, dtype=torch.bool)
        valid[4, 1] = False
        for v in NEW:
            for s in (8, 16, 32):
                t, _ = target(y, valid, (64 // s, 96 // s), protocol(v))
                self.assertTrue(((t >= 0) & (t <= 1)).all())
                torch.testing.assert_close(
                    t.sum((-2, -1)),
                    y.sum((-2, -1)) * valid / s**2,
                    atol=1e-5,
                    rtol=3e-6,
                )
                if v == "e5":
                    self.assertTrue((t[:4, 0] <= t[:4, 1]).all())

    def test_nested_changes_only_paired_cups(self):
        x = torch.tensor([[[[0.7, 0.1]], [[0.2, 0.9]]]]).repeat(2, 1, 1, 1)
        out = _nested(x, torch.tensor([True, False]))
        torch.testing.assert_close(out[:, 1], x[:, 1])
        torch.testing.assert_close(out[1], x[1])
        torch.testing.assert_close(out[0, 0], torch.tensor([[0.2, 0.6]]))

    def test_soft_target_stationary(self):
        t = torch.tensor([[[[0.1, 0.6]], [[0.3, 0.9]]]])
        z = t.logit().requires_grad_()
        soft_loss(z, t, torch.ones(1, 2, dtype=torch.bool)).backward()
        torch.testing.assert_close(z.grad, torch.zeros_like(z.grad))

    def test_missing_label_invariance_and_gradients(self):
        y = torch.zeros(3, 2, 64, 64)
        y[:, 0, 14:27, 24:43] = 1
        y[:, 1, 8:60, 8:60] = 1
        valid = torch.tensor([[True, True], [False, True], [True, False]])
        weights = [8, 4, 2, 1]
        for v in NEW:
            logits = tuple(
                torch.randn(3, 2, n, n, requires_grad=True) for n in (64, 8, 4, 2)
            )
            stats = {}
            obj = ashs_loss(logits, y, valid, weights, protocol(v), stats)
            other = ashs_loss(
                logits,
                y.masked_fill(~valid[..., None, None], float("nan")),
                valid,
                weights,
                protocol(v),
            )
            torch.testing.assert_close(obj, other)
            self.assertEqual(len(stats), 9 if v in ("e4", "e5") else 6)
            if v in ("e4", "e5"):
                self.assertEqual(stats["s4_oc_excess_fraction"][1].item(), 1)
            self.assertEqual(stats["s4_oc_alpha"][1].item(), 2)
            obj.backward()
            for z in logits:
                self.assertTrue(z.grad.isfinite().all())
                self.assertEqual(z.grad[~valid].abs().sum().item(), 0)
                self.assertGreater(z.grad[valid].abs().sum().item(), 0)


class Integration(unittest.TestCase):
    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_native_aux_no_architecture_or_inference_change(self):
        plan = {
            "model": "anatodino_b",
            "backbone": "d7",
            "modules": "none",
            "head_weights": [8, 4, 2, 1],
        }
        original = model_from_plan(plan)
        net = model_from_plan(dict(plan, adaptation={"ashs": protocol("e5")}))
        net.load_state_dict(original.state_dict(), strict=True)
        x = torch.randn(2, 3, 64, 96)
        with torch.no_grad():
            ref, out = original.train()(x), net.train()(x)
            self.assertEqual(
                [z.shape[-2:] for z in out], [(64, 96), (8, 12), (4, 6), (2, 3)]
            )
            self.assertTrue(all(z.shape[-2:] == (64, 96) for z in ref))
            torch.testing.assert_close(out[0], ref[0])
            torch.testing.assert_close(net.eval()(x), original.eval()(x))

    def test_adjacent_comparisons_only(self):
        rows = []
        for ds in ("g1020", "origa"):
            for model, gain in [
                ("d7", 0),
                ("d7_e3", 0.01),
                ("d7_e5", 0.02),
                ("d7_e4", 0.03),
            ]:
                rows.append(
                    {
                        "model": model,
                        "dataset": ds,
                        "oc_dice": 0.8 + gain,
                        "od_dice": 0.96,
                        "mean_dice": 0.88 + gain / 2,
                        **dict.fromkeys(EXTRA, 1 - gain),
                    }
                )
        steps = incremental(rows, ("g1020", "origa"), ("e3", "e5", "e4"))
        self.assertEqual(len(steps), 6)
        last = next(
            r for r in steps if r["dataset"] == "macro" and r["model"] == "d7_e5"
        )
        self.assertEqual(last["reference"], "d7_e4")
        self.assertAlmostEqual(last["delta_oc_dice_pp"], -1)
        self.assertAlmostEqual(last["delta_oc_hd95"], 0.01)

    def test_invalid_options(self):
        base = ["root", "--model", "anatodino_b", "--backbone", "d7", "--d7-ashs", "e5"]
        with contextlib.redirect_stderr(io.StringIO()):
            for opts in (
                ["--test"],
                ["--d7-ds", "ds2"],
                ["--size", "250"],
                ["--modules", "a"],
                ["--backbone", "d7_abc"],
                ["--backbone", "d6"],
            ):
                with self.assertRaises(SystemExit):
                    arguments(base + opts)

    def test_protocol_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "six.json").write_text(
                json.dumps({"crop": "test", "usable": {"origa": 12}})
            )
            for part in ("image", "mask"):
                folder = root / "origa" / "ROIs" / part
                folder.mkdir(parents=True)
                for i in range(12):
                    Image.new("L", (32, 32)).save(folder / f"{i}.png")
            ref = job_for(root, root / "out", "origa", 292, "d7")
            self.assertNotIn("ashs", ref.plan.settings["adaptation"])
            paths = {ref.plan.directory}
            for v in NEW:
                job = variant_job(ref, v)
                paths.add(job.plan.directory)
                self.assertEqual(job.plan.settings["adaptation"]["ashs"], protocol(v))
                self.assertEqual(job.plan.manifest(root), ref.plan.manifest(root))
                self.assertEqual(job.args.modules, "none")
                self.assertFalse(job.args.test)
            self.assertEqual(len(paths), 6)
            self.assertFalse((root / "out").exists())
            with self.assertRaises(ValueError):
                variant_job(ref, "e0")
            ref.plan.settings["protocol"] = "B1-full4475"
            with (
                patch("run_d7_abc.job_for", return_value=ref),
                patch("run_d7_abc.check_baseline"),
                patch("run_d7_abc.inspect_run") as status,
                patch("run_d7_abc.checkpoint") as ck,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                status.return_value = ("new", [])
                with self.assertRaisesRegex(ValueError, "Missing completed D7"):
                    prepare(root, root / "out", ["origa"], ())
                status.return_value = ("reuse", [])
                self.assertEqual(prepare(root, root / "out", ["origa"], ()), [ref])
                ck.assert_called_once()
