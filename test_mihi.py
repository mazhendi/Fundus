"""Protocol tests with synthetic manifests. No held-out ROI is decoded."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mihi_data import SIZES, partitions
from plan_data import grouped_ids
from run_mihi import EXPERIMENTS, METRICS, MODELS, aggregate, prepare
from train import make_optimizer


def records(ds):
    def record(i, source, tag="x"):
        name = f"{tag}{i:04d}"
        return {
            "dataset": ds,
            "id": name,
            "source_split": source,
            "annotation": "both",
            "sha256": ds + name,
            "roi_hash": ds + name,
        }

    if ds == "refuge":
        return [
            record(i, "train", tag)
            for tag, count in (("g", 40), ("n", 360))
            for i in range(1, count + 1)
        ] + [record(i, "val" if i < 400 else "test") for i in range(800)]
    tr, va, te = SIZES[ds]
    return [
        record(i, "train" if ds == "gamma" or i < tr + va else "test")
        for i in range(tr + va + te)
    ]


def splits(ds, rows):
    return partitions(rows, grouped_ids(rows, None), ds)


class MiHiTests(unittest.TestCase):
    def test_sizes_and_replay(self):
        for ds, sizes in SIZES.items():
            rows = records(ds)
            parts = splits(ds, rows)
            self.assertEqual(parts, splits(ds, rows[::-1]))
            self.assertEqual(len(parts), 5 if ds == "refuge" else 1)
            for s in parts:
                self.assertEqual(tuple(map(len, s.parts)), sizes)
                self.assertEqual(len(set().union(*s.parts)), sum(sizes))
                self.assertEqual(
                    sum(s.overlap.values()), 0 if ds == "gamma" else sizes[2]
                )
                if ds in ("drishti", "rim"):
                    self.assertEqual(
                        set(s.parts[-1]),
                        {
                            f"{ds}/ROIs/image/{r['id']}.png"
                            for r in rows
                            if r["source_split"] == "test"
                        },
                    )

    def test_zeiss_strata(self):
        rows = records("refuge")
        draws = splits("refuge", rows)
        self.assertEqual(len({frozenset(s.parts[2]) for s in draws}), 5)
        for s in draws:
            self.assertEqual(
                [sum("/g" in p for p in part) for part in s.parts], [27, 3, 10]
            )
            self.assertEqual(
                [sum("/n" in p for p in part) for part in s.parts], [297, 33, 30]
            )
        rows[0]["id"] = "bad"
        with self.assertRaises(ValueError):
            splits("refuge", rows)

    def test_reject_cross_split_duplicates(self):
        for field in ("sha256", "roi_hash"):
            rows = records("rim")
            rows[0][field] = rows[-1][field]
            with self.assertRaises(ValueError):
                splits("rim", rows)

    def test_fixed_grid(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            datasets = ["drishti", "rim", "refuge"]
            rows = [r for ds in datasets for r in records(ds)]
            args = SimpleNamespace(
                root=root,
                dest=root / "dest",
                datasets=datasets,
                experiments=list(EXPERIMENTS),
            )
            for r in rows:
                for name in ("image", "mask"):
                    d = root / r["dataset"] / "ROIs" / name
                    d.mkdir(parents=True, exist_ok=True)
                    (d / (r["id"] + ".png")).touch()
            with patch(
                "run_mihi.inventory",
                return_value=(
                    rows,
                    {"audit_sha256": "a", "crop": "test"},
                    grouped_ids(rows, None),
                ),
            ):
                jobs = prepare(args)
                self.assertEqual(len(jobs), 56)
                self.assertEqual(
                    [j.plan.settings["optimizer"] for j in jobs],
                    ["adam"] * 28 + ["adamw"] * 28,
                )
                self.assertEqual(
                    len({j.plan.settings["split_sha256"] for j in jobs}), 7
                )
                for j in jobs:
                    a, s = j.args, j.plan.settings
                    self.assertEqual(
                        (
                            a.size,
                            a.epochs,
                            a.batch,
                            a.seed,
                            a.split_seed,
                            a.augment,
                            a.patience,
                        ),
                        (256, 50, 8, 292, 1337, "strong", 0),
                    )
                    self.assertTrue(a.amp and a.tta and a.cache and not a.test)
                    self.assertEqual(s["head_weights"], [8, 4, 2, 1])
                    self.assertEqual(
                        (a.backbone, a.modules),
                        (j.code, "none" if j.code == "d7" else "abc"),
                    )
                    self.assertEqual(
                        (s["optimizer"], a.lr), EXPERIMENTS[s["experiment"]]
                    )
                (args.dest / "splits" / "rim-1.json").write_text("{}")
                with self.assertRaises(ValueError):
                    prepare(args)

    def test_optimizers(self):
        for name, lr in EXPERIMENTS.values():
            p = torch.nn.Parameter(torch.ones(1))
            opt = make_optimizer([p], lr, name)
            self.assertIs(
                type(opt), torch.optim.Adam if name == "adam" else torch.optim.AdamW
            )
            self.assertEqual(opt.defaults["lr"], lr)
            self.assertEqual(opt.defaults["weight_decay"], 1e-4)
        with self.assertRaises(ValueError):
            make_optimizer([], 1e-4, "sgd")

    def test_equal_dataset_weight_and_matched_deltas(self):
        rows = [
            dict(
                dataset=ds,
                experiment=e,
                model=m,
                repeat=i + 1,
                **dict.fromkeys(METRICS, score + 0.05 * (m == MODELS[0])),
            )
            for ds, score, n in (("rim", 0.4, 1), ("refuge", 0.8, 5))
            for i in range(n)
            for e in EXPERIMENTS
            for m in MODELS
        ]
        table, contrasts = aggregate(rows, ["rim", "refuge"], EXPERIMENTS)
        for r in table:
            if r["dataset"] == "macro":
                self.assertAlmostEqual(
                    r["mean_dice"], 0.65 if r["model"] == MODELS[0] else 0.6
                )
        for r in contrasts:
            self.assertAlmostEqual(
                r["oc_iou"], 0.05 if "abc_minus" in r["comparison"] else 0
            )
        with self.assertRaises(ValueError):
            aggregate(rows[:-1], ["rim", "refuge"], EXPERIMENTS)
