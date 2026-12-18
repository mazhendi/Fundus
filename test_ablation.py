import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

from evaluate import on_grid
from fundus_data import ROI, BalancedDomains
from metrics import scale_groups


class Ablation(unittest.TestCase):
    def test_balance(self):
        rows = [
            (Path(f"Domain{d}/train/ROIs/image/{i}.png"), None)
            for d, n in enumerate([2, 5, 10], 1)
            for i in range(n)
        ]
        sampler = BalancedDomains(rows, 1337)
        sampler.set_epoch(4)
        indices = list(sampler)
        self.assertEqual(len(indices), len(rows))
        self.assertEqual(indices, list(sampler))
        domains = [rows[i][0].parents[3].name for i in indices]
        self.assertEqual(sorted(Counter(domains).values()), [5, 6, 6])
        for i in range(0, 16, 4):
            self.assertEqual(len(set(domains[i : i + 4])), 3)
        sampler.set_epoch(5)
        self.assertNotEqual(indices, list(sampler))

    def test_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.png"
            im = Image.new("L", (121, 121), 255)
            im.paste(0, (13, 17, 48, 55))
            im.save(p)
            x, y = ROI([(p, p)], 96, mask_size=64)[0]
            self.assertEqual(x.shape[-1], 96)
            torch.testing.assert_close(y, ROI([(p, p)], 64)[0][1])
            z = torch.tensor([[[[-9.0, 1.0], [1.0, 1.0]]]])
            self.assertLess(on_grid(z, 1).item(), 0)
            self.assertIs(on_grid(z, 2), z)

    def test_groups(self):
        rows = [
            {
                "image": str(i),
                "gt_oc_height": i,
                "oc_dice": i / 10,
                "od_dice": 1,
                "vcdr_mae": None,
            }
            for i in reversed(range(9))
        ]
        groups = scale_groups(rows)
        self.assertEqual(groups["small"]["max_height"], 1)
        self.assertEqual(groups["middle"]["n"], 5)
        self.assertEqual(groups["large"]["min_height"], 7)
        self.assertEqual(scale_groups(rows[:3]), {})
