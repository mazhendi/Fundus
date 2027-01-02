"""Offline tests for spatially gated ASIM and the six-dataset V5 screen."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import run_six_d7_v5 as screen
from model import build_model, training_loss
from plan_b import arguments
from run_d7_abc import EXTRA, METRICS
from test_d6 import TinySpatial


def model(family):
    torch.manual_seed(292)
    return build_model("anatodino_b", backbone=family, modules="abc")


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class GateTests(unittest.TestCase):
    def test_identity_at_initialization_and_unchanged_bc(self):
        baseline = model("d7_abc_v2").eval()
        rng = torch.get_rng_state()
        candidate = model(screen.BACKBONE).eval()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for group in ("decoders", "reassembly", "heads", "spatial", "up"):
            torch.testing.assert_close(
                getattr(candidate, group).state_dict(),
                getattr(baseline, group).state_dict(),
                atol=0,
                rtol=0,
            )
        x = torch.randn(1, 3, 65, 97)
        with torch.no_grad():
            torch.testing.assert_close(candidate(x), baseline(x), atol=0, rtol=0)
            for feat, block, original in zip(
                candidate.spatial(x)[:3], candidate.asim, baseline.asim, strict=True
            ):
                gain = 2 * block.gate(feat).sigmoid()
                self.assertEqual(gain.shape, feat[:, :1].shape)
                self.assertTrue((gain == 1).all())
                block.gate[-1].bias.fill_(1)
                torch.testing.assert_close(
                    block(feat),
                    feat
                    + 2 * torch.sigmoid(torch.tensor(1.0)) * (original(feat) - feat),
                )

    def test_four_heads_partial_labels_and_gate_gradients(self):
        net = model(screen.BACKBONE)
        x = torch.randn(2, 3, 64, 96)
        truth = torch.rand(2, 2, 64, 96).round()
        flags = torch.tensor([[False, True], [True, True]])
        for step in range(2):
            net.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                preds = net(x)
            self.assertEqual(len(preds), 4)
            training_loss(preds, truth, flags, [8, 4, 2, 1]).backward()
            for block in net.asim:
                for layer in (block.gate[-1], block.spectral.expand, block.gate[0]):
                    grad = layer.weight.grad
                    self.assertTrue(grad.isfinite().all())
                    self.assertEqual(
                        bool(grad.abs().sum()), step > 0 or layer is not block.gate[0]
                    )
                with torch.no_grad():
                    block.gate[-1].weight.normal_(0, 0.1)


def fixture():
    return [
        dict(dataset=d, model=m, **dict.fromkeys(screen.FOUR, 0.7))
        for d in screen.DATASETS
        for m in screen.ALL_MODELS
    ]


class ScreenTests(unittest.TestCase):
    def test_paths(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", screen.BACKBONE]
        for v in ("none", "a", "b", "c", "ab", "ac", "bc", "abc"):
            expected = (
                "d7" if v == "none" else screen.BACKBONE if "a" in v else "d7_abc_v2"
            )
            self.assertEqual(arguments(opts + ["--modules", v]).backbone, expected)
        with self.assertRaises(ValueError):
            screen.make_job(None, "v5_ab")

    def test_unrounded_ranks_ties_and_model_wise_macro(self):
        rows = fixture()
        for i, r in enumerate(rows):
            if r["model"] == screen.CANDIDATE:
                r.update(dict.fromkeys(screen.FOUR, 0.800001))
            if i % 9 == screen.DATASETS.index(r["dataset"]):
                r.update(oc_iou=0.9, oc_dice=0.8, od_iou=0.800001)
        raw, gaps, wins = screen.tables(rows)
        self.assertEqual((len(raw), len(gaps), len(wins)), (63, 28, 7))
        self.assertEqual(
            [r["status"] for r in gaps[:4]], ["first", "behind", "first", "tie"]
        )
        self.assertAlmostEqual(gaps[1]["vs_best_pp"], -9.9999)
        self.assertEqual(wins[0]["strict_first"], 2)
        self.assertFalse(wins[0]["all_four_including_ties"])
        self.assertTrue(wins[-1]["all_four_strict"])
        for bad in [
            rows[:-1],
            rows + rows[:1],
            [dict(rows[0], oc_iou=float("nan")), *rows[1:]],
        ]:
            with self.assertRaises(ValueError):
                screen.tables(bad)

    def test_train_only_six_and_refuse_missing_history(self):
        values = [{**dict.fromkeys((*METRICS, *EXTRA), 0.7), **r} for r in fixture()]
        jobs = [
            NS(
                code=r["model"],
                label=str(i),
                plan=NS(directory=Path(str(i)), settings={}),
            )
            for i, r in enumerate(fixture())
        ]
        done = {j.label for j in jobs if j.code != screen.CANDIDATE}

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
                "run_d7_abc.validation",
                side_effect=lambda j, h, d: values[int(j.label)],
            ),
            patch("builtins.print"),
        ):
            args = NS(root=Path(td), out=Path(td), dry_run=False, report_only=True)
            with self.assertRaises(ValueError):
                screen.run(args)
            args.report_only = False
            screen.run(args)
            self.assertEqual(prepare.call_args.kwargs["reuse_only"], screen.MODELS)
            self.assertEqual(trainer.call_count, 6)
            for name, size in [
                ("runs", 54),
                ("four_metrics", 63),
                ("vs_best", 28),
                ("wins", 7),
            ]:
                with next(Path(td).rglob(name + ".csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), size)
            done.remove("1")
            with self.assertRaises(RuntimeError):
                screen.run(args)
            self.assertEqual(trainer.call_count, 6)
