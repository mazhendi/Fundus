import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


def pairs(root, domain, split):
    base = root / f"Domain{domain}" / split / "ROIs"
    imgs = sorted((base / "image").glob("*.png"))
    masks = {x.name: x for x in (base / "mask").glob("*.png")}
    if not imgs or {x.name for x in imgs} != masks.keys():
        raise ValueError(f"Empty or unmatched images and masks: {base}")
    return [(p, masks[p.name]) for p in imgs]


def source_split(root, target, seed):
    rng = random.Random(seed)
    train, val = [], []
    for domain in range(1, 5):
        if domain == target:
            continue
        rows = pairs(root, domain, "train")
        rng.shuffle(rows)
        k = max(1, round(len(rows) * 0.1))
        if k >= len(rows):
            raise ValueError("Insufficient source samples")
        val.extend(rows[:k])
        train.extend(rows[k:])
    return train, val


class ROI(Dataset):
    def __init__(self, rows, size, augment=False, mask_size=None, validity=None):
        self.validity = validity
        self.mask_size = (mask_size or size,) * 2
        self.rows, self.size, self.augment = rows, (size, size), augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image, mask = self.rows[i]
        with Image.open(image) as im, Image.open(mask) as lab:
            if im.size != lab.size:
                raise ValueError(f"Size mismatch: {image}")
            x = im.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
            y = lab.convert("L").resize(self.mask_size, Image.Resampling.NEAREST)
        x = torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 127.5 - 1
        y = torch.from_numpy(np.array(y))
        # OC first, then OD including the cup. DoFE grayscale encoding.
        if y.max() <= 2:
            raise ValueError(f"Unexpected class-index mask: {mask}")
        y = torch.stack([y <= 50, y <= 200]).float()
        if self.augment and random.random() < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        if self.validity is not None:
            valid = torch.tensor(self.validity[image], dtype=torch.bool)
            y[~valid] = 0
            return x, y, valid
        return x, y


class BalancedDomains(Sampler):
    """Cycle through source domains and reshuffle exhausted pools."""

    def __init__(self, rows, seed):
        self.seed = seed
        self.epoch = 1
        self.count = len(rows)
        self.groups = {}
        for i, (image, _) in enumerate(rows):
            self.groups.setdefault(image.parents[3].name, []).append(i)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.count

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        domains = sorted(self.groups)
        pools = {d: [] for d in domains}
        for i in range(self.count):
            d = domains[(i + self.epoch - 1) % len(domains)]
            if not pools[d]:
                pools[d] = self.groups[d].copy()
                rng.shuffle(pools[d])
            yield pools[d].pop()
