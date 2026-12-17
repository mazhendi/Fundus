import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import train


class Pipeline(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mask = np.full((64, 64), 255, dtype=np.uint8)
            mask[12:52, 12:52] = 128
            mask[24:40, 24:40] = 0

            def create(domain, split):
                base = root / f'Domain{domain}' / split / 'ROIs'
                for kind in ('mask', 'image'):
                    (base / kind).mkdir(parents=True)
                    for i in range(2):
                        Image.fromarray(mask).save(base / kind / f'{i}.png')

            for d in (1, 2, 3):
                create(d, 'train')
            tr, val = train.source_split(root, 4, 1337)
            self.assertEqual(len(tr), 3)
            self.assertFalse(set(tr) & set(val))
            _, y = train.ROI(tr, 64)[0]
            self.assertEqual(y.sum((1, 2)).tolist(), [256, 1600])
            torch.testing.assert_close(train.dice(y, y), torch.ones(2))
            args = ['train.py', folder, '--size', '64', '--out', str(root / 'runs')]
            with patch.object(sys, 'argv', args):
                train.main()
            ck = root / 'runs/d4-seed1337/best.pt'
            self.assertTrue(ck.exists())
            create(4, 'test')
            with patch.object(sys, 'argv', args + ['--test', str(ck)]):
                train.main()


if __name__ == '__main__':
    unittest.main()
