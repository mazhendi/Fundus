"""Offline tests for matched Six4475 training, early stopping, and reporting."""

import csv
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import run_v2_es100 as es
from plan_data import Plan
from run_d6 import Job
from test_six_d7_v2 import scores


def template(folder):
    opts = [
        "images",
        "--dataset",
        "rim",
        "--model",
        "anatodino_b",
        "--backbone",
        "d7_abc_v2",
        "--modules",
        "abc",
        "--check-baseline",
        "--out",
        str(folder),
        "--epochs",
        "50",
        "--seed",
        "292",
    ]
    args = es.arguments(opts)
    settings = {
        "epochs": 50,
        "patience": 0,
        "head_weights": [8, 4, 2, 1],
        "eta_min": 1e-6,
        "clip_norm": 1.0,
    }
    plan = Plan(
        *[[(Path("images/x"), None)] * n for n in es.S11["rim"]],
        settings,
        folder / "abc",
    )
    return Job("d7_v2_abc", opts, args, plan)


class EarlyStop(unittest.TestCase):
    def test_only_budget_changed(self):
        old = template(Path("previous"))
        j = es.extend(old, Path("new"))
        self.assertEqual((old.args.epochs, old.args.patience), (50, 0))
        self.assertEqual(
            j.plan.settings, dict(old.plan.settings, epochs=100, patience=30)
        )
        self.assertEqual(j.plan.directory, Path("new/abc"))
        self.assertIs(j.plan.validation, old.plan.validation)
        self.assertEqual(
            (j.args.lr, j.args.batch, j.args.augment, j.args.weights),
            (2e-4, 8, "strong", "imagenet"),
        )
        self.assertTrue(j.args.tta and j.args.cache and j.args.amp)
        with self.assertRaises(ValueError):
            es.extend(old, old.args.out)
        with self.assertRaises(ValueError):
            es.execute(old, train=True)
        old.args.augment = "flip"
        with self.assertRaises(ValueError):
            es.extend(old, Path("new"))

    def test_ties_and_cap(self):
        flat = [{"mean_dice": 0.8}] * 31
        self.assertFalse(es.finished(flat[:-1]))
        self.assertTrue(es.finished(flat))
        with self.assertRaises(ValueError):
            es.finished(flat + [{"mean_dice": 0.9}])
        gains = [{"mean_dice": i / 100} for i in range(1, 101)]
        self.assertFalse(es.finished(gains[:-1]))
        self.assertTrue(es.finished(gains))
        with self.assertRaises(ValueError):
            es.finished(gains + gains[:1])

    def test_real_fit_resume_and_best(self):
        class Tiny(torch.nn.Conv2d):
            def forward(self, x):
                return (super().forward(x),) * 4

        sample = (
            torch.ones(3, 8, 8),
            torch.ones(2, 8, 8),
            torch.ones(2, dtype=torch.bool),
        )
        with (
            tempfile.TemporaryDirectory() as td,
            patch("train.model_from_plan", side_effect=lambda _: Tiny(3, 2, 1)),
            patch("train.initialize"),
            patch("train.ROI", return_value=[sample]),
            patch(
                "train.validate", side_effect=[(0.6, 0.9)] * 5 + [(0.8, 0.9)] * 31
            ) as val,
            patch("builtins.print"),
        ):
            job = es.extend(template(Path("previous")), Path(td))
            a, p = job.args, job.plan
            a.workers = 0
            es.fit(a, "cpu", plan=p, stop_after=22)
            a.resume = True
            es.fit(a, "cpu", plan=p)
            rows = json.loads((p.directory / "history.json").read_text())
            self.assertEqual((len(rows), val.call_count), (36, 36))
            self.assertTrue(es.finished(rows))
            es.checkpoint(job, rows)
            self.assertEqual(
                torch.load(p.directory / "best.pt", weights_only=True)["epoch"], 6
            )
            self.assertEqual(
                torch.load(p.directory / "last.pt", weights_only=True)["epoch"], 36
            )
            # CPU fixture lacks the production AMP flag.
            with patch.object(es, "inspect_run", return_value=("resume", rows)):
                self.assertEqual(es.inspect(job)[0], "reuse")

    def test_report_only_and_historical_are_read_only(self):
        old = template(Path("previous"))
        j = es.extend(old, Path("new"))
        with patch.object(es, "fit") as fit:
            for candidate in (old, j):
                with self.assertRaises(RuntimeError):
                    es.execute(candidate)
            fit.assert_not_called()
        with (
            patch.object(es.six, "prepare", return_value=([], {"reuse": 0})),
            self.assertRaises(ValueError),
        ):
            es.prepare(NS(root=None, history=None))

    def test_comparison_keys_units_and_macros(self):
        old, new = scores(), scores()
        for row in new:
            if row["dataset"] == "rim" and row["model"] == "d7_v2_abc":
                row["oc_iou"] += 0.03
                row["od_assd"] -= 0.12
        with tempfile.TemporaryDirectory() as td:
            es.reports(Path(td), old, new[::-1])
            with (Path(td) / "vs50.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 56)
            abc = {r["dataset"]: r for r in rows if r["model"] == "d7_v2_abc"}
            self.assertAlmostEqual(float(abc["rim"]["delta_oc_iou_pp"]), 3.0)
            self.assertAlmostEqual(float(abc["macro_six"]["delta_oc_iou_pp"]), 0.5)
            self.assertAlmostEqual(float(abc["macro_six"]["delta_od_assd"]), -0.02)
            with self.assertRaises(ValueError):
                es.reports(Path(td), old[:-1], new)

    def test_unrounded_ranks(self):
        rows = scores()
        for r in rows:
            if r["dataset"] == "rim" and r["model"] == "d7_v2_abc":
                r.update(oc_dice=0.5000001, od_dice=0.5)
        ranks = es.abc_ranks(es.six.tables(rows)[0], "es100")
        self.assertEqual(len(ranks), 28)
        rim = {r["metric"]: r for r in ranks if r["dataset"] == "rim"}
        self.assertEqual(rim["oc_dice"]["status"], "first")
        self.assertEqual(rim["od_dice"]["status"], "tie")
        self.assertEqual(rim["oc_iou"]["rank"], 8)

    def test_custom_worker_oom_fallback(self):
        jobs = [NS(plan=NS(directory=i)) for i in range(4)]
        calls = []

        def work(j):
            i = j.plan.directory
            calls.append(i)
            return None if i == 0 and calls.count(i) == 1 else i

        with (
            patch("nas_queue.pool", ThreadPoolExecutor),
            patch("nas_queue.cached", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            q = es.Queue(NS(parallel="2"))
            self.assertEqual(q.run(jobs, worker=work), list(range(4)))
            self.assertEqual(q.width, 1)
            self.assertEqual(sorted(calls), [0, 0, 1, 2, 3])
