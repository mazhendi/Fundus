"""Synthetic cohort, scheduling and report checks for the E1-only queue."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_seven_v2 as seven
from plan_data import S11, grouped_ids
from run_mihi import MODELS
from test_mihi import records


class SevenTests(unittest.TestCase):
    def test_fixed_cli(self):
        a = seven.arguments_for_queue([])
        self.assertEqual(
            (a.parallel, a.max_parallel, a.experiments), ("auto", 4, ("e1",))
        )
        self.assertEqual(
            seven.arguments_for_queue(["--max-parallel", "1"]).parallel, "1"
        )
        with patch("sys.stderr"):
            for option in ("--test", "--experiments", "--modules", "--backbone"):
                with self.assertRaises(SystemExit):
                    seven.arguments_for_queue([option, "d7"])

    def test_manifest_and_jobs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = seven.arguments_for_queue(
                [
                    "--root",
                    tmp,
                    "--gamma-root",
                    tmp,
                    "--dest",
                    str(root / "out"),
                    "--dry-run",
                ]
            )
            with self.assertRaises(FileNotFoundError):
                seven.prepare(args)
            (root / "gamma.json").touch()
            meta = {
                "protocol": "full4475",
                "crop": "test",
                "audit_sha256": "fake",
                "usable": {ds: sum(S11[ds]) for ds in seven.EXTRA},
            }
            (root / "six.json").write_text(json.dumps(meta))
            rows = [r for ds in seven.PAPER for r in records(ds)]
            extra = [
                {
                    "dataset": ds,
                    "id": str(i),
                    "sha256": ds + str(i),
                    "roi_hash": ds + str(i),
                    "oc_valid": int(ds != "g1020" or i >= 230),
                    "od_valid": 1,
                }
                for ds in seven.EXTRA
                for i in range(sum(S11[ds]))
            ]
            for r in rows + extra:
                for sub in ("image", "mask"):
                    folder = root / r["dataset"] / "ROIs" / sub
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / (r["id"] + ".png")).touch()
            with (
                patch(
                    "run_mihi.inventory",
                    return_value=(rows, meta, grouped_ids(rows, None)),
                ),
                patch("plan_data.full_audit", return_value=extra),
                patch("run_seven_v2.Queue") as queue,
            ):
                seven.run(args)
                queue.assert_not_called()
                jobs, counts = seven.prepare(args)
            self.assertEqual(MODELS, ("d7_abc_v2", "d7"))
            self.assertEqual(counts, {"new": 7})
            self.assertEqual(len(jobs), 7)
            self.assertEqual(len({j.plan.directory for j in jobs}), 7)
            self.assertEqual(sum(j.args.dataset == "refuge" for j in jobs), 1)
            self.assertEqual({j.plan.settings["repeat"] for j in jobs}, {1})
            self.assertTrue((args.dest / "splits/refuge-1.json").exists())
            self.assertFalse((args.dest / "splits/refuge-2.json").exists())
            self.assertEqual(len(list((args.dest / "splits").glob("*.json"))), 7)
            self.assertTrue(
                all(
                    j.code == "d7_abc_v2"
                    and j.args.modules == "abc"
                    and not j.args.test
                    for j in jobs
                )
            )
            g = next(j for j in jobs if j.args.dataset == "g1020")
            self.assertEqual(
                sum(v["oc"] for v in g.plan.settings["supervision"].values()), 790
            )
            self.assertNotEqual(g.plan.settings["supervision"]["validation"]["oc"], 153)
            g.plan.settings["optimizer"] = "adamw"
            with self.assertRaises(ValueError):
                seven.check(g)
            g.plan.settings["optimizer"] = "adam"
            args.dry_run = False

            def fake_score(j):
                return {
                    "dataset": j.args.dataset,
                    "epochs": 50,
                    "model": j.code,
                    **dict.fromkeys(seven.METRICS, 0.5),
                }

            with (
                patch.object(seven, "prepare", return_value=(jobs, {"cached": 7})),
                patch("nas_queue.cached", side_effect=fake_score),
                patch("nas_queue.calibrate") as probe,
                patch("nas_queue.pool") as pool,
            ):
                seven.run(args)
                probe.assert_not_called()
                pool.assert_not_called()
            with (args.dest / "reports/v2_abc_e1_seven_once/runs.csv").open() as f:
                report = list(csv.DictReader(f))
            self.assertEqual(len(report), 7)
            self.assertEqual({r["optimizer"] for r in report}, {"adam"})

    def test_single_draw_and_macro(self):
        rows = [
            {
                "dataset": ds,
                "repeat": i,
                **dict.fromkeys(seven.METRICS, 0.3 if ds == "refuge" else 0.0),
            }
            for ds, i in seven.EXPECTED
        ]
        scores = {r["dataset"]: r["oc_dice"] for r in seven.summarize(rows)}
        self.assertAlmostEqual(scores["refuge"], 0.3)
        self.assertNotIn("refuge_sd", scores)
        with self.assertRaises(ValueError):
            seven.summarize(
                [dict(r, repeat=2) if r["dataset"] == "refuge" else r for r in rows]
            )
        self.assertAlmostEqual(scores["mihi5_macro"], 0.3 / 5)
        self.assertAlmostEqual(scores["s11_extra_macro"], 0)
        self.assertAlmostEqual(scores["all7_macro"], 0.3 / 7)
        with self.assertRaises(ValueError):
            seven.summarize(rows[:-1] + [rows[0]])
