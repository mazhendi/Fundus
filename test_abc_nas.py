"""Offline checks for V2 structural NAS, including an entire synthetic evolution."""

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import torch

import nas_queue as workers
import run_abc_nas as run
from model import model_from_plan
from nas_cells import SPACE, Grid, validate
from run_six_d7_v2 import DATASETS, MODELS
from test_d6 import TinySpatial


def template(d):
    return Obj(
        args=Obj(
            dataset=d,
            lr=2e-4,
            weights="imagenet",
            augment="strong",
            tta=True,
            eval_size=256,
            sampler="random",
            epochs=50,
            batch=8,
            size=256,
            seed=292,
            split_seed=1337,
            patience=0,
            test=False,
            amp=True,
            cache=True,
            workers=4,
        ),
        plan=Obj(
            settings={
                "model": "anatodino_b",
                "backbone": "d7_abc_v2",
                "modules": "abc",
                "head_weights": [8, 4, 2, 1],
                "adaptation": {},
            }
        ),
        code="d7_v2_abc",
    )


def genes(i=0):
    return {k: v[i % len(v)] for k, v in SPACE.items()}


class NASTests(unittest.TestCase):
    def test_reject_duplicates_and_drift(self):
        with self.assertRaises(ValueError):
            validate(dict(genes(), b_path="shuffle", b_side="shuffle+concat"))
        with self.assertRaises(ValueError):
            validate(dict(genes(), lr=0.1))
        t = template("rim")
        j = run.nas_job(t, Path("example"), genes())
        self.assertNotIn("nas_genes", t.plan.settings)
        self.assertEqual(j.plan.settings["head_weights"], [8, 4, 2, 1])
        for field, value in (
            ("patience", 1),
            ("epochs", 49),
            ("lr", 1.0e-3),
            ("test", True),
        ):
            bad = template("rim")
            setattr(bad.args, field, value)
            with self.assertRaises(ValueError):
                run.nas_job(bad, Path("example"), genes())

    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_cells_ds4_and_strict_restore(self):
        for i in range(7):
            g = genes(i)
            if i == 3:
                g["b_side"] = "single"
            settings = run.nas_job(template("rim"), Path("x"), g).plan.settings
            self.assertGreater(run.check_graph(settings), 0)
            net = model_from_plan(settings).eval()
            clone = model_from_plan(
                json.loads(json.dumps(settings, sort_keys=True))
            ).eval()
            clone.load_state_dict(net.state_dict(), strict=True)
            with torch.no_grad():
                x = torch.randn(1, 3, 65, 97)
                torch.testing.assert_close(net(x), clone(x))

    def test_grid_initially_bilinear(self):
        x = torch.randn(2, 8, 6, 5)
        torch.testing.assert_close(
            Grid(8)(x),
            torch.nn.functional.interpolate(
                x, scale_factor=2, mode="bilinear", align_corners=False
            ),
        )

    def test_select_parallel(self):
        self.assertEqual(
            workers.choose(
                [
                    {"workers": i + 1, "images_s": s}
                    for i, s in enumerate((22, 40, 42, 41))
                ]
            ),
            2,
        )
        self.assertEqual(
            workers.choose(
                [{"workers": i + 1, "images_s": s} for i, s in enumerate((44, 45))]
            ),
            1,
        )

    def test_oom_preserves_completed(self):
        jobs = [Obj(plan=Obj(directory=i)) for i in range(5)]
        attempts = []

        def work(j):
            i = j.plan.directory
            attempts.append(i)
            return None if i == 0 and attempts.count(i) == 1 else i

        q = workers.Queue(Obj(parallel="2"))
        with (
            patch.object(workers, "pool", ThreadPoolExecutor),
            patch.object(workers, "cached", return_value=None),
            patch.object(workers, "run_job", work),
        ):
            self.assertEqual(q.run(jobs), list(range(5)))
        self.assertEqual(q.width, 1)
        self.assertEqual(sorted(attempts), [0, 0, 1, 2, 3, 4])

    def test_verify_cache(self):
        t = template("rim")
        t.code = "d7"
        t.plan.settings["supervision"] = {
            "validation": {"images": 24, "od": 24, "oc": 24}
        }
        t.label = "control"
        history = [
            {"epoch": i, "oc_dice": 0.8, "od_dice": 0.9, "mean_dice": 0.85}
            for i in range(1, 51)
        ]
        row = dict(
            dataset="rim",
            model="d7",
            seed=292,
            n=24,
            oc_valid=24,
            od_valid=24,
            best_epoch=1,
            oc_iou=0.7,
            od_iou=0.8,
            **history[0],
        )
        run.verify(t, history, row)
        with self.assertRaises(ValueError):
            run.verify(t, history, dict(row, oc_dice=0.9))
        with self.assertRaises(ValueError):
            run.verify(t, history[:-1], row)

    @unittest.skipUnless(find_spec("optuna"), "Optuna required for evolution")
    def test_entire_budget_replay_and_finalists(self):
        controls = [
            dict(dataset=d, model=m, **dict.fromkeys(run.FOUR, 0.6))
            for d in DATASETS
            for m in MODELS
        ]
        templates = {d: template(d) for d in DATASETS}
        sizes = []

        def simulate(jobs):
            sizes.append(len(jobs))
            return [
                dict(
                    dataset=j.args.dataset,
                    model=j.code,
                    **dict.fromkeys(run.FOUR, 0.7 + (i // 4) / 1000),
                )
                for i, j in enumerate(jobs)
            ]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "check_graph", return_value=27_000_000),
            patch.object(run.Queue, "run", side_effect=simulate),
        ):
            dest = Path(tmp)
            args = Obj(dest=dest, parallel="auto", dry_run=False)
            for _ in range(2):
                with redirect_stdout(io.StringIO()):
                    run.search(args, templates, controls, "source")
            self.assertEqual(sizes, [32, 32, 32, 32, 6] * 2)
            ids = set()
            for i in range(4):
                record = json.loads((dest / f"generation_{i + 1}.json").read_text())
                self.assertEqual(len(record["parent_pool"]), 8 if i else 0)
                ids.update(g["architecture"] for g in record["graphs"])
            self.assertEqual(len(ids), 32)
            self.assertEqual(
                json.loads((dest / "winner.json").read_text())["all_four_strict"], 6
            )
            with self.assertRaises(ValueError):
                run.search(args, templates, controls, "different")
