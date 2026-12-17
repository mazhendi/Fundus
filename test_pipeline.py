import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import train
from fundus_data import ROI, source_split
from metrics import measure
from model import dice


class Pipeline(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mask = np.full((64, 64), 255, dtype=np.uint8)
            mask[12:52, 12:52] = 128
            mask[24:40, 24:40] = 0

            def create(domain, split):
                base = root / f"Domain{domain}" / split / "ROIs"
                for kind in ("mask", "image"):
                    (base / kind).mkdir(parents=True)
                    for i in range(2):
                        Image.fromarray(mask).save(base / kind / f"{i}.png")

            for d in (1, 2, 3):
                create(d, "train")
            tr, val = source_split(root, 4, 1337)
            self.assertEqual(len(tr), 3)
            self.assertFalse(set(tr) & set(val))
            _, y = ROI(tr, 64)[0]
            self.assertEqual(y.sum((1, 2)).tolist(), [256, 1600])
            torch.testing.assert_close(dice(y, y), torch.ones(2))
            args = ["train.py", folder, "--size", "64", "--out", str(root / "runs")]
            with patch.object(sys, "argv", args):
                train.main()
            ck = root / "runs/d4-seed1337/best.pt"
            self.assertTrue(ck.exists())
            with patch.object(sys, "argv", args + ["--epochs", "2", "--resume"]):
                train.main()
            history = json.loads((ck.parent / "history.json").read_text())
            self.assertEqual([r["epoch"] for r in history], [1, 2])
            create(4, "test")
            with patch.object(sys, "argv", args + ["--test", str(ck)]):
                train.main()

            stats = json.loads((ck.parent / "best-test/summary.json").read_text())
            self.assertEqual(stats["metrics"]["n"], 2)
            self.assertTrue((ck.parent / "best-test/0.png").exists())
            with (
                patch.object(sys, "argv", args + ["--test", str(ck), "--target", "1"]),
                self.assertRaisesRegex(ValueError, "target mismatch"),
            ):
                train.main()

    def test_metrics(self):
        masks = np.zeros((2, 10, 10), dtype=bool)
        masks[0, 3:7, 3:7] = True
        masks[1, 1:9, 1:9] = True
        same = measure(masks, masks)
        for key in ("oc_dice", "od_iou"):
            self.assertEqual(same[key], 1.0)
        for key in ("oc_hd95", "od_assd", "vcdr_mae", "outside_fraction"):
            self.assertEqual(same[key], 0.0)
        empty = measure(np.zeros_like(masks), masks)
        self.assertIsNone(empty["vcdr_mae"])
        self.assertGreater(empty["oc_assd"], 0.0)
        short = masks.copy()
        short[0, 3:5] = False
        self.assertEqual(measure(short, masks)["vcdr_mae"], 0.25)
        self.assertEqual(measure(np.roll(masks, 1, axis=1), masks)["oc_hd95"], 1.0)


if __name__ == "__main__":
    unittest.main()
