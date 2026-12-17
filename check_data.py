"""Validate the published DoFE ROI layout before starting experiments."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from fundus_data import pairs


def audit(root):
    seen = {}
    for domain, counts in enumerate(((50, 51), (99, 60), (320, 80), (320, 80)), 1):
        for split, n in zip(("train", "test"), counts):
            rows = pairs(root, domain, split)
            if len(rows) != n:
                raise ValueError(
                    f"Domain{domain}/{split}: expected {n}, got {len(rows)}"
                )
            for img, mask in rows:
                with Image.open(img) as x, Image.open(mask) as y:
                    if x.size != y.size or x.size != (800, 800):
                        raise ValueError(f"Unexpected dimensions: {img}")
                    key = hashlib.sha256(x.convert("RGB").tobytes()).hexdigest()
                    if key in seen:
                        raise ValueError(f"Duplicate image: {img}, {seen[key]}")
                    seen[key] = img
                    hist = np.bincount(np.array(y.convert("L")).ravel(), minlength=256)
                    if set(np.flatnonzero(hist)) != {0, 128, 255}:
                        raise ValueError(f"Check {mask}: {np.flatnonzero(hist)}")
            print(f"Domain{domain}/{split}: {n} pairs OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
