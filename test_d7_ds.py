"""Offline checks for the D7 deep-supervision experiment."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from model import loss, model_from_plan, training_loss
from plan_b import arguments
from plan_data import build_plan
from run_d6 import job_for
from run_d7_ds import NEW, prepare, variant_job
from test_d6 import TinySpatial


class D7Supervision(unittest.TestCase):
    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_active_heads_loss_and_gradients(self):
        x = torch.randn(2, 3, 64, 96)
        y = torch.rand(2, 2, 64, 96).round()
        valid = torch.tensor([[True, True], [False, True]])
        altered = y.clone()
        altered[1, 0] = 1 - y[1, 0]
        plan = {"model": "anatodino_b", "backbone": "d7", "modules": "none"}
        torch.manual_seed(292)
        ref = model_from_plan(plan)
        with torch.no_grad():
            original = ref.train()(x)
        for n in range(1, 5):
            weights = [8, 4, 2, 1][:n]
            torch.manual_seed(292)
            net = model_from_plan(dict(plan, head_weights=weights))
            net.load_state_dict(ref.state_dict(), strict=True)
            seen = []
            for i, head in enumerate(net.heads):
                head.register_forward_hook(
                    lambda m, a, b, i=i, seen=seen: seen.append(i)
                )
            outputs = net.train()(x)
            self.assertEqual(seen, list(range(n)))
            torch.testing.assert_close(outputs, original[:n])
            total = training_loss(outputs, y, valid, weights)
            expected = sum(
                (0.5**i) * loss(z, y, valid) for i, z in enumerate(outputs)
            ) / sum(0.5**i for i in range(n))
            torch.testing.assert_close(total, expected)
            torch.testing.assert_close(
                total, training_loss(outputs, altered, valid, weights)
            )
            total.backward()
            for i, head in enumerate(net.heads):
                self.assertEqual(head.weight.grad is not None, i < n)
            for block in net.decoders:
                self.assertGreater(block[0][0].weight.grad.abs().sum().item(), 0)
            seen.clear()
            with torch.no_grad():
                torch.testing.assert_close(net.eval()(x), original[0])
            self.assertEqual(seen, [0])

    def test_cli_plain_d7_only(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for opts in (
                [],
                ["--model", "anatodino_b", "--backbone", "d7_abc"],
                ["--model", "anatodino_b", "--backbone", "d7", "--modules", "a"],
            ):
                with self.assertRaises(SystemExit):
                    arguments(["root", *opts, "--d7-ds", "ds2"])

    def test_ds4_legacy_and_isolation(self):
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
            explicit = build_plan(arguments(ref.opts + ["--d7-ds", "DS4"]))
            self.assertEqual(ref.plan.directory, explicit.directory)
            self.assertEqual(ref.plan.settings, explicit.settings)
            paths = {explicit.directory}
            for depth, variant in enumerate(NEW, 1):
                job = variant_job(ref, variant)
                self.assertEqual(
                    job.plan.settings["head_weights"], [8, 4, 2, 1][:depth]
                )
                self.assertEqual(job.plan.manifest(root), ref.plan.manifest(root))
                self.assertEqual(job.args.modules, "none")
                self.assertFalse(job.args.test)
                paths.add(job.plan.directory)
            self.assertEqual(len(paths), 4)
            self.assertFalse((root / "out").exists())
            ref.plan.train.reverse()
            with self.assertRaises(ValueError):
                variant_job(ref, "ds1")

    @patch("run_d7_abc.checkpoint")
    @patch("run_d7_abc.inspect_run")
    @patch("run_d7_abc.check_baseline")
    @patch("run_d7_abc.job_for")
    def test_queue_never_trains_control(self, make, check, status, ck):
        from types import SimpleNamespace

        def control(root, out, ds, seed, code):
            plan = SimpleNamespace(
                settings={"protocol": "B1-full4475"},
                train=[],
                validation=[],
                test=[],
                directory=out,
            )
            return SimpleNamespace(code=code, label=ds, plan=plan, args=None)

        make.side_effect = control

        def variant(job, v):
            return control(None, None, job.label, 292, "d7_" + v)

        with (
            patch("run_d7_ds.variant_job", side_effect=variant),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            status.return_value = ("new", [])
            with self.assertRaisesRegex(ValueError, "Missing completed D7"):
                prepare(None, None)
            status.side_effect = lambda j: ("reuse" if j.code == "d7" else "new", [])
            jobs = prepare(None, None)
            self.assertEqual(ck.call_count, 2)
            self.assertEqual(
                [j.code for j in jobs],
                [k for k in ("d7", "d7_ds1", "d7_ds2", "d7_ds3") for _ in range(2)],
            )
