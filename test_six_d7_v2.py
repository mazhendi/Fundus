"""Offline checks for the six-cohort V2 queue and its validation tables."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import run_six_d7_v2 as six


def scores():
    rows = []
    for ds in six.DATASETS:
        for code in six.MODELS:
            v = 0.5
            if code == "d7_v2_abc":
                v += 0.04 if ds in six.SCREEN else -0.01
            rows.append(dict(dataset=ds, model=code, **dict.fromkeys(six.METRICS, v)))
    return rows


class SixV2(unittest.TestCase):
    def test_balanced_macro_and_contribution_sign(self):
        rows = scores()
        raw, changes, effects = six.tables(rows)
        self.assertEqual((len(raw), len(changes), len(effects)), (72, 49, 21))
        abc = {r["dataset"]: r["oc_iou"] for r in raw if r["model"] == "d7_v2_abc"}
        self.assertAlmostEqual(abc["macro_screen2"], 0.54)
        self.assertAlmostEqual(abc["macro_additional4"], 0.49)
        self.assertAlmostEqual(abc["macro_six"], 0.5 + 0.02 / 3)
        refs = {r["module"]: r["reference"] for r in effects}
        self.assertEqual(refs, {"A": "d7_v2_bc", "B": "d7_v2_ac", "C": "d7_v2_ab"})
        for r in effects:
            if r["dataset"] == "macro":
                self.assertAlmostEqual(r["delta_mean_dice_pp"], 2 / 3)
                self.assertAlmostEqual(r["delta_od_iou_pp"], 2 / 3)
                self.assertAlmostEqual(r["delta_oc_hd95"], 0.02 / 3)
        for invalid in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                six.tables(invalid)

    def test_protect_every_historical_variant(self):
        for ds in six.SCREEN:
            job = NS(args=NS(dataset=ds), plan=NS(directory=Path(ds)))
            for status in ("new", "resume"):
                with (
                    patch.object(six, "inspect_run", return_value=(status, [])),
                    self.assertRaises(ValueError),
                ):
                    six.inspect(job)

    def test_queue_and_safe_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def job(ds, code):
                return NS(
                    args=NS(dataset=ds, test=False),
                    code=code,
                    label=ds + code,
                    plan=NS(
                        settings={
                            "protocol": "B1-full4475",
                            "head_weights": [8, 4, 2, 1],
                        },
                        directory=root / ds / code,
                        train=[],
                        validation=[],
                        test=[],
                    ),
                )

            def status(j):
                if j.args.dataset in six.SCREEN:
                    return "reuse", []
                if j.label == "rimd7":
                    return "resume", []
                return "new", []

            with (
                patch.object(
                    six,
                    "job_for",
                    side_effect=lambda r, o, ds, seed, code: job(ds, code),
                ),
                patch.object(
                    six,
                    "variant_job",
                    side_effect=lambda j, v: job(j.args.dataset, "d7_v2_" + v),
                ),
                patch.object(six, "check_baseline") as check,
                patch.object(six, "inspect_run", side_effect=status),
                patch.object(six, "checkpoint") as verify,
                patch.object(six, "launch") as launch,
                patch("builtins.print"),
            ):
                jobs, counts = six.prepare(root, root)
                self.assertEqual(counts, Counter(reuse=16, new=31, resume=1))
                self.assertEqual(check.call_count, 6)
                self.assertEqual(verify.call_count, 16)
                for ds in six.DATASETS:
                    self.assertEqual(
                        tuple(j.code for j in jobs if j.args.dataset == ds), six.MODELS
                    )
                args = NS(root=root, out=root, dry_run=True, report_only=False)
                six.run(args)
                args.dry_run = False
                args.report_only = True
                with self.assertRaises(ValueError):
                    six.run(args)
                launch.assert_not_called()

    def test_full_queue_reuses_screen_and_writes_all_reports(self):
        import csv

        results = scores()
        jobs = [
            NS(args=NS(dataset=r["dataset"]), label=str(i), code=r["model"])
            for i, r in enumerate(results)
        ]
        done = {j.label for j in jobs if j.args.dataset in six.SCREEN}
        new = set()

        def launch(j, status, dest):
            self.assertEqual(status, "new")
            self.assertIn(j.args.dataset, six.ADDITIONAL)
            self.assertNotIn(j.label, done)
            done.add(j.label)
            new.add(j.label)

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(
                six, "prepare", return_value=(jobs, Counter(reuse=16, new=32))
            ),
            patch.object(
                six,
                "inspect_run",
                side_effect=lambda j: ("reuse" if j.label in done else "new", []),
            ),
            patch.object(six.torch.cuda, "is_available", return_value=True),
            patch.object(six, "launch", side_effect=launch),
            patch.object(
                six, "validation", side_effect=lambda j, h, d: results[int(j.label)]
            ),
            patch("builtins.print"),
        ):
            args = NS(root=Path(td), out=Path(td), dry_run=False, report_only=False)
            six.run(args)
            self.assertEqual(len(new), 32)
            for filename, expected in {
                "runs": 48,
                "ablation": 72,
                "comparison": 49,
                "marginal": 21,
            }.items():
                with next(args.out.rglob(filename + ".csv")).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), expected)
