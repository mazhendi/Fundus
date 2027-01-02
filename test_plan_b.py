import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from evaluate import predict
from plan_b import arguments
from plan_data import augment_batch, build_plan, partition


class PlanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for d in range(1, 5):
            for split in ("train", "test"):
                for k in ("image", "mask"):
                    base = self.root / f"Domain{d}" / split / "ROIs" / k
                    base.mkdir(parents=True)
                    for j in range(5):
                        (base / f"{j}.png").touch()

    def plan(self, *args):
        return build_plan(arguments([str(self.root), *args]))

    def test_intra(self):
        p = self.plan()
        self.assertEqual(
            p.manifest(self.root), self.plan("--seed", "19").manifest(self.root)
        )
        self.assertEqual(len(set(p.train + p.validation + p.test)), 10)
        self.assertTrue(
            all(
                im.parents[3].name == "Domain2"
                for im, _ in p.train + p.validation + p.test
            )
        )
        self.assertEqual(
            [len(g) for g in partition(range(159), str, 7, True)], [111, 24, 24]
        )

    def test_zero(self):
        p = self.plan("--mode", "zero", "--dataset", "refuge")
        self.assertEqual(
            {im.parents[3].name for im, _ in p.test}, {"Domain3", "Domain4"}
        )
        self.assertEqual(
            {im.parents[3].name for im, _ in p.train + p.validation},
            {"Domain1", "Domain2"},
        )
        with self.assertRaises(ValueError):
            self.plan("--mode", "zero", "--sources", "rim", "drishti")

    def test_patient_groups(self):
        csv = self.root / "ids.csv"
        csv.write_text(
            "image,patient_id\n"
            + "".join(
                f"{p.relative_to(self.root).as_posix()},{p.stem}\n"
                for p in self.root.glob("Domain*/**/image/*.png")
            )
        )
        p = self.plan("--patients", str(csv))
        groups = [
            {im.stem for im, _ in rows} for rows in [p.train, p.validation, p.test]
        ]
        self.assertEqual(sum(map(len, groups)), 5)
        self.assertEqual(len(set.union(*groups)), 5)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.plan("--patients", str(csv), "--mode", "zero")

    def test_augmentation(self):
        y = torch.zeros(16, 2, 32, 32)
        y[:, 1, 8:24, 8:24] = 1
        y[:, 0, 10:14, 14:19] = 1
        x = y[:, 1:2].expand(-1, 3, -1, -1) * 2 - 1
        u, v = augment_batch(x, y, "strong")
        self.assertTrue((v[:, 0] <= v[:, 1]).all())
        self.assertTrue(((v == 0) | (v == 1)).all())
        self.assertGreater(
            ((u[:, 0] > 0) == v[:, 1].bool()).float().mean().item(), 0.95
        )

    def test_tta(self):
        plan = SimpleNamespace(settings={"tta": True})
        x = torch.tensor([[[[6.0, 6.0], [-6.0, 6.0]], [[6.0, -6.0], [6.0, 6.0]]]])
        mask = predict(torch.nn.Identity(), x, 2, plan)
        self.assertTrue(torch.equal(mask[:, 0], (x[:, 0] > 0) & (x[:, 1] > 0)))
        self.assertTrue(torch.equal(mask[:, 1], x[:, 1] > 0))
