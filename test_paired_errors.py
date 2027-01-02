"""Small synthetic validation cases. No training runs or datasets required."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from evaluate import predict, probabilities
from paired_errors import compare_image, macro, paired_stats, report
from run_six_d6 import checkpoint, verify_dice


def sample(i, ds="g1020", valid=(True, True)):
    y, x = np.mgrid[:40, :40]
    square = (y - 20) ** 2 + (x - 20) ** 2
    gt = np.stack([square <= (4 + i) ** 2, square <= 18**2])
    rgb = np.tile(gt[:1].astype(float), (3, 1, 1))
    a = gt.astype(float)
    a[0] = np.roll(a[0], 1, axis=1)
    b = gt.astype(float)
    r = compare_image(rgb, gt, valid, {"d0": (a, a), "d6": (a, b)})
    r.update(dataset=ds, image=f"{ds}/hidden_{i}", group=f"{ds}-{i}")
    return r


class PairedTests(unittest.TestCase):
    def test_geometry(self):
        r = sample(2)
        a, b = r["d0"], r["d6"]
        self.assertEqual(a["oc_centroid_px"], 1)
        self.assertEqual(a["oracle_centroid_dice"], 1)
        self.assertEqual(b["oc_dice"], 1)
        self.assertEqual(b["gain_both_dice"], 0)
        self.assertLess(b["no_tta_dice"], b["tta_only_dice"])
        self.assertEqual(b["threshold_0.50_dice"], b["tta_only_dice"])
        self.assertGreater(a["left_signed_px"], 0)
        self.assertLess(a["right_signed_px"], 0)

    def test_partial_masks_and_pairing(self):
        rows = [sample(0), sample(1, valid=(False, True))]
        self.assertIsNone(rows[1]["d6"]["oc_dice"])
        self.assertIsNone(rows[1]["d0"]["vcdr_mae"])
        rows[1]["d6"]["od_dice"] = 0.8
        table, _ = paired_stats("x", rows, ["oc_dice", "od_dice"], 200, 0)
        self.assertEqual([r["n"] for r in table], [1, 2, None])
        self.assertAlmostEqual(table[-1]["d6"], 0.95)

    def test_cluster_pairing_and_macro(self):
        rows = [
            {"group": "A", "d0": {"k": 0}, "d6": {"k": 1}},
            {"group": "A", "d0": {"k": 1}, "d6": {"k": 0}},
        ]
        a = paired_stats("a", rows, ["k"], 100, 0)
        self.assertTrue(np.all(a[1]["k"] == 0))
        b = paired_stats("b", rows[:1], ["k"], 100, 1)
        self.assertEqual(macro("macro", [a, b])[0]["delta"], 0.5)

    def test_report(self):
        rows = [sample(i, ds) for ds in ("g1020", "drishti") for i in range(5)]
        rows.append(sample(5, valid=(False, True)))
        with TemporaryDirectory() as d:
            dest = Path(d)
            report(rows, dest, repeats=100)
            with (dest / "paired.csv").open() as f:
                n = {(r["dataset"], r["metric"]): r["n"] for r in csv.DictReader(f)}
            self.assertEqual(n["pooled_source", "oc_dice"], "5")
            self.assertEqual(n["pooled_six", "od_dice"], "11")
            self.assertEqual(n["pooled_six", "oc_dice"], "10")
            self.assertIn("hidden_", (dest / "private/per_image.csv").read_text())
            self.assertTrue((dest / "summary.md").is_file())
            for path in dest.iterdir():
                if path.is_file():
                    self.assertNotIn("hidden_", path.read_text())

    def test_pre_product_probabilities(self):
        x = torch.rand(3, 2, 8, 8)

        def model(x):
            return x + torch.linspace(-2, 1, 8)

        raw, avg = probabilities(model, x, 8, True)
        self.assertTrue(torch.equal(raw, model(x).sigmoid()))
        expected = (
            raw
            + model(x.flip(-1)).flip(-1).sigmoid()
            + model(x.flip(-2)).flip(-2).sigmoid()
        ) / 3
        self.assertTrue(torch.allclose(avg, expected))
        expected[:, 0] *= expected[:, 1]
        self.assertTrue(
            torch.equal(
                expected >= 0.5,
                predict(model, x, 8, SimpleNamespace(settings={"tta": True})),
            )
        )

    def test_reject_wrong_score(self):
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            verify_dice([sample(2)], "d6", {"oc_dice": 0.9, "od_dice": 1})

    def test_reject_mismatched_checkpoint(self):
        with TemporaryDirectory() as d:
            plan = SimpleNamespace(
                directory=Path(d), settings={}, manifest=lambda _: {"validation": ["a"]}
            )
            args = SimpleNamespace(
                root=None, seed=292, target="rim", size=256, eval_size=256
            )
            torch.save(
                {"plan": {}, "splits": {"validation": ["b"]}}, Path(d) / "best.pt"
            )
            with self.assertRaisesRegex(ValueError, "splits mismatch"):
                checkpoint(
                    SimpleNamespace(plan=plan, args=args),
                    [{"mean_dice": 0.8, "epoch": 2}],
                )
