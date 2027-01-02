"""Check OC-only refinement, four-head training and read-only V8 controls."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import d7_abc_v2 as v2
import run_six_d7_v9 as screen
from d7_abc_v9 import adaptation
from model import build_model, training_loss
from plan_b import arguments
from run_d7_abc import EXTRA, METRICS
from test_d6 import TinySpatial


def model(family=screen.BACKBONE):
    torch.manual_seed(292)
    return build_model("anatodino_b", backbone=family, modules="abc")


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class CupResidualTest(unittest.TestCase):
    def test_shared_v2_weights_rng_and_outputs(self):
        ref = model("d7_abc_v2")
        rng = torch.get_rng_state()
        net = model()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        shared = {k: v for k, v in net.state_dict().items() if ".cup_refine." not in k}
        torch.testing.assert_close(shared, ref.state_dict(), rtol=0, atol=0)
        block = net.decoders[0].cup_refine
        self.assertEqual(sum(p.numel() for p in block.parameters()), 4800)
        self.assertEqual(block.project.weight.count_nonzero(), 0)
        self.assertEqual(block.dw.groups, 64)
        self.assertEqual(net.heads[0].groups, 2)
        x = torch.randn(2, 3, 65, 97)
        with torch.no_grad():
            logits = net(x)
            self.assertEqual([out.shape for out in logits], [(2, 2, 65, 97)] * 4)
            torch.testing.assert_close(logits, ref(x), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(
                net.eval()(x), ref.eval()(x), rtol=1e-5, atol=1e-6
            )

    def test_only_s1_oc_changes_and_od_has_no_residual_gradient(self):
        net = model()
        x = torch.randn(2, 3, 64, 96)
        branch = net.decoders[0].cup_refine
        with torch.no_grad():
            before = net(x)
            branch.project.weight.normal_(std=0.05)
        after = net(x)
        self.assertFalse(torch.equal(before[0][:, 0], after[0][:, 0]))
        torch.testing.assert_close(before[0][:, 1], after[0][:, 1], rtol=0, atol=0)
        torch.testing.assert_close(before[1:], after[1:], rtol=0, atol=0)
        valid = torch.tensor([[False, True], [False, True]])
        training_loss(
            after, torch.rand_like(after[0]).round(), valid, [8, 4, 2, 1]
        ).backward()
        for p in branch.parameters():
            self.assertEqual(p.grad.count_nonzero(), 0)
        for layer in (net.decoders[0][0][0], net.decoders[0][1][0]):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)

    def test_amp_and_partial_labels_unlock_detail_filters_after_first_step(self):
        net = model()
        opt = torch.optim.SGD(net.parameters(), lr=0.01)
        branch = net.decoders[0].cup_refine
        x = torch.randn(2, 3, 64, 96)
        target = torch.rand(2, 2, 64, 96).round()
        valid = torch.tensor([[False, True], [True, True]])
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                outputs = net(x)
            training_loss(outputs, target, valid, [8, 4, 2, 1]).backward()
            for layer in (branch.project, *net.heads):
                self.assertTrue(layer.weight.grad.isfinite().all())
                self.assertGreater(layer.weight.grad.abs().sum(), 0)
            for layer in (branch.dw, branch.norm):
                self.assertEqual(bool(layer.weight.grad.abs().sum()), step > 0)
            opt.step()
        restored = model().eval()
        restored.load_state_dict(net.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(restored(x), net.eval()(x))


class ScreenTest(unittest.TestCase):
    def test_cli_and_metadata(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", screen.BACKBONE]
        self.assertEqual(arguments(opts).modules, "abc")
        for modules in ("none", "a", "b", "c", "ab", "ac", "bc", "abc"):
            self.assertEqual(
                arguments(opts + ["--modules", modules]).backbone, screen.BACKBONE
            )
            for k in ("skip", "upsample", "bridge"):
                self.assertEqual(adaptation(modules)[k], v2.adaptation(modules)[k])
        with self.assertRaises(ValueError):
            screen.make_job(None, "v9_ab")

    def test_v8_rank_and_read_only_queue(self):
        rows = [
            dict(
                dataset=d,
                model=m,
                **dict.fromkeys((*METRICS, *EXTRA, *screen.FOUR), 0.8),
            )
            for d in screen.DATASETS
            for m in screen.ALL_MODELS
        ]
        rows[8].update(oc_dice=0.800002)
        rows[9].update(oc_dice=0.800001, od_dice=0.800001)
        rows[19].update(dict.fromkeys(screen.FOUR, 0.800001))
        scores, gaps, wins = screen.tables(rows)
        self.assertEqual((len(scores), len(gaps), len(wins)), (70, 28, 7))
        self.assertEqual(gaps[0]["leaders"], "d7_v8_abc")
        self.assertEqual(gaps[0]["rank"], 2)
        self.assertAlmostEqual(gaps[0]["vs_v8_abc_pp"], -0.0001)
        self.assertAlmostEqual(gaps[0]["vs_v2_abc_pp"], 0.0001)
        self.assertFalse(wins[0]["all_four_including_ties"])
        self.assertTrue(wins[1]["all_four_strict"])
        self.assertTrue(wins[2]["all_four_including_ties"])
        self.assertFalse(wins[2]["all_four_strict"])
        with self.assertRaises(ValueError):
            screen.tables(rows[:8] + rows[9:])
        jobs = [
            NS(
                code=r["model"],
                label=str(i),
                plan=NS(directory=Path(str(i)), settings={}),
            )
            for i, r in enumerate(rows)
        ]
        done = {j.label for j in jobs if j.code != screen.CANDIDATE}
        self.assertEqual(len(done), 54)

        def launch(job, status, dest):
            self.assertEqual(job.code, screen.CANDIDATE)
            done.add(job.label)

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(screen, "prepare_matched", return_value=jobs) as prepare,
            patch(
                "run_d7_abc.inspect_run",
                side_effect=lambda j: ("reuse" if j.label in done else "new", []),
            ),
            patch("run_d7_abc.torch.cuda.is_available", return_value=True),
            patch("run_d7_abc.model_from_plan"),
            patch("run_d7_abc.initialize"),
            patch("run_d7_abc.launch", side_effect=launch) as trainer,
            patch(
                "run_d7_abc.validation", side_effect=lambda j, h, d: rows[int(j.label)]
            ),
            patch("builtins.print"),
        ):
            args = NS(root=Path(td), out=Path(td), dry_run=False, report_only=True)
            with self.assertRaises(ValueError):
                screen.run(args)
            self.assertEqual(prepare.call_args.kwargs["reuse_only"], screen.CONTROLS)
            self.assertIn("d7_v8_abc", screen.CONTROLS)
            args.report_only = False
            screen.run(args)
            self.assertEqual(trainer.call_count, 6)
            for name, count in (
                ("runs", 60),
                ("four_metrics", 70),
                ("wins", 7),
                ("vs_best", 28),
            ):
                with next(Path(td).rglob(name + ".csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), count)
            done.remove("8")
            with self.assertRaises(RuntimeError):
                screen.run(args)
            self.assertEqual(trainer.call_count, 6)
