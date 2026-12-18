"""Regression tests for the 4475-record protocol."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from fundus_data import ROI
from metrics import measure, scale_groups, summarize
from model import loss
from plan_b import arguments
from plan_data import S11, build_plan, exact_partition, grouped_ids
from prepare_six import convert
from test_six import png
from train import cached, validate


class FullTests(unittest.TestCase):
    def test_missing_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "audit.csv").touch()
            with self.assertRaisesRegex(ValueError, "Missing six.json"):
                build_plan(arguments([d, "--dataset", "g1020"]))

    def test_grouping(self):
        entries = [
            {"dataset": "d", "id": str(i), "sha256": raw, "roi_hash": roi}
            for i, (raw, roi) in enumerate(
                [("a", "i"), ("a", "j"), ("b", "j"), ("c", "k"), ("d", "l")]
            )
        ]
        mapping = {f"d/ROIs/image/{i}.png": str(min(i, 2)) for i in range(4)}
        ids = grouped_ids(entries, mapping)
        self.assertEqual(len(set(ids.values())), 2)
        self.assertEqual(len(set(grouped_ids(entries, None).values())), 3)

    def test_exact_s11(self):
        self.assertEqual(tuple(map(sum, zip(*S11.values()))), (3132, 669, 674))
        for seed in range(10):
            parts = exact_partition(
                range(1345), lambda i: i // 2 if i < 14 else i, seed, S11["chaksu"]
            )
            self.assertEqual(tuple(map(len, parts)), S11["chaksu"])
            self.assertEqual(len(set.union(*map(set, parts))), 1345)
            for a in range(0, 14, 2):
                self.assertTrue(any(a in p and a + 1 in p for p in parts))

    def test_gradients(self):
        z = torch.randn(3, 2, 4, 4, requires_grad=True)
        y = torch.rand_like(z)
        valid = torch.tensor([[False, True], [True, False], [True, True]])
        objective = loss(z, y, valid)
        torch.testing.assert_close(objective, loss(z[valid], y[valid]))
        objective.backward()
        self.assertEqual(z.grad[~valid].abs().sum(), 0)
        self.assertGreater(z.grad[valid].abs().sum(), 0)

    def test_validation(self):
        x = torch.full((2, 2, 2, 2), 8.0)
        truth = torch.ones_like(x)
        truth[0, 0] = 0
        flags = torch.tensor([[False, True], [True, True]])
        scores = validate(torch.nn.Identity(), [(x, truth, flags)], "cpu")
        self.assertEqual(scores, [1.0, 1.0])

    def test_denominators(self):
        t = np.ones((2, 4, 4), dtype=bool)
        rows = [
            dict(image=str(i), **measure(t, t, v))
            for i, v in enumerate([(0, 1), (1, 0), (1, 1)])
        ]
        self.assertIsNone(rows[0]["oc_dice"])
        self.assertIsNone(rows[1]["od_hd95"])
        self.assertIsNone(rows[1]["vcdr_bias"])
        summary = summarize(rows)
        self.assertEqual(
            [
                summary[k]
                for k in ["n", "oc_valid", "od_valid", "vcdr_valid", "paired_n"]
            ],
            [3, 2, 2, 1, 1],
        )
        self.assertIsNone(summarize(rows[:1])["mean_dice"])
        self.assertEqual(scale_groups(rows), {})

    def test_convert_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp, ZipFile(io.BytesIO(), "w") as z:
            root = Path(tmp)
            dest = root / "g1020" / "ROIs"
            for k in ("image", "mask"):
                (dest / k).mkdir(parents=True)
            z.writestr("x", png(Image.new("RGB", (64, 64))))
            rows = []
            valid = {}
            for i, tags in enumerate([["disc"], ["cup"], ["disc", "disc"]]):
                lab = Image.new("L", (64, 64))
                lab.paste(1 if i != 1 else 2, (20, 20, 40, 40))
                z.writestr(f"m{i}", png(lab))
                shapes = [
                    {
                        "label": t,
                        "points": [
                            [10 + j, 10],
                            [52 - j, 10],
                            [50 - j, 52],
                            [10 + j, 52],
                        ],
                    }
                    for j, t in enumerate(tags)
                ]
                z.writestr(f"j{i}", json.dumps({"shapes": shapes}))
                info = convert(
                    ("g1020", str(i), "all", z, "x", f"m{i}", f"j{i}"), root, full=True
                )
                self.assertEqual(info["status"], "ok")
                paths = tuple(dest / k / f"{i}.png" for k in ("image", "mask"))
                rows.append(paths)
                valid[paths[0]] = (info["oc_valid"], info["od_valid"])
            dataset = ROI(rows, 64, validity=valid)
            _, y, flags = next(iter(DataLoader(cached(dataset, 0), batch_size=3)))
            self.assertEqual(
                flags.tolist(), [[False, True], [True, False], [False, True]]
            )
            self.assertEqual(y[~flags].sum(), 0)
            self.assertTrue((y[flags].sum((-1, -2)) > 0).all())
