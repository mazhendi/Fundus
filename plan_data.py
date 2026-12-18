"""KBS-style independent cohorts on pre-cropped Fundus ROIs."""

import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import torch
import torch.nn.functional as F

from fundus_data import pairs

DOFE = {"rim": (2,), "drishti": (1,), "refuge": (3, 4)}

DATASETS = (*DOFE, "origa", "g1020", "chaksu")


@dataclass
class Plan:
    train: list
    validation: list
    test: list
    settings: dict
    directory: Path

    def manifest(self, root):
        return {
            key: [im.relative_to(root).as_posix() for im, _ in getattr(self, key)]
            for key in ("train", "validation", "test")
        }


def patients(path):
    if path is None:
        return None
    mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["image"].strip().replace(chr(92), "/")
            pid = row["patient_id"].strip()
            if not key or not pid or key in mapping:
                raise ValueError("Missing or duplicate patient mapping: " + key)
            mapping[key] = pid
    return mapping


def partition(rows, key, seed, holdout):
    """Randomize groups once, independently of the model seed."""
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    ids = sorted(groups)
    n = len(ids)
    if n < (3 if holdout else 2):
        raise ValueError("Insufficient independent groups")
    random.Random(seed).shuffle(ids)
    ntest = math.ceil(0.15 * n) if holdout else 0
    nval = max(1, round(0.15 * n))
    cuts = (0, n - ntest - nval, n - ntest, n)
    return tuple(
        [row for name in ids[i:j] for row in groups[name]] for i, j in pairwise(cuts)
    )


def build_plan(a):
    six_path = a.root / "six.json"
    six = (
        json.loads(six_path.read_text(encoding="utf-8")) if six_path.exists() else None
    )
    default_sources = DATASETS if six else DOFE
    zero = a.mode == "zero"
    target = a.target
    sources = (
        sorted(a.sources or [name for name in default_sources if name != target])
        if zero
        else [target]
    )
    if (
        (not zero and a.sources)
        or len(set(sources)) != len(sources)
        or (zero and target in sources)
    ):
        raise ValueError("Use distinct sources excluding the zero-shot target")
    mapping = patients(a.patients)

    def key(row):
        name = row[0].relative_to(a.root).as_posix()
        if mapping is None:
            return name
        if name not in mapping:
            raise ValueError("Missing patient ID for " + name)
        return mapping[name]

    def cohort(name):
        if six or name not in DOFE:
            base = a.root / name / "ROIs"
            images = sorted((base / "image").glob("*.png"))
            masks = {p.name: p for p in (base / "mask").glob("*.png")}
            if not images or {p.name for p in images} != masks.keys():
                raise ValueError(f"Empty or unmatched external ROI set: {base}")
            if six and len(images) != six["usable"][name]:
                raise ValueError(f"Incomplete cohort: {base}")
            return [(p, masks[p.name]) for p in images]
        return [
            row
            for d in DOFE[name]
            for split in ("train", "test")
            for row in pairs(a.root, d, split)
        ]

    train, val, test = [], [], []
    # Split separately per source, so both train and validation represent each.
    for source in sources:
        tr, va, te = partition(
            cohort(source), key, f"{a.split_seed}:{source}", not zero
        )
        train.extend(tr)
        val.extend(va)
        test.extend(te)
    if zero:
        test = cohort(target)
    partitions = [train, val, test]
    for identify in (key, lambda row: row[0].resolve()):
        seen = set()
        for part in partitions:
            current = {identify(row) for row in part}
            if seen & current:
                raise ValueError("Group or image overlaps between partitions")
            seen.update(current)
    settings = {
        "protocol": "B1",
        "mode": a.mode,
        "sources": sources,
        "dataset": target,
        "split_seed": a.split_seed,
        "split_unit": "patient" if mapping is not None else "image",
        "augment": a.augment,
        "tta": a.tta,
        "epochs": a.epochs,
        "eta_min": 1e-6,
        "clip_norm": 1.0,
        "patience": a.patience,
    }
    out = a.out
    if six:
        settings["protocol"] = "B1-six"
        settings["crop"] = six["crop"]
        out = out / "six"
    directory = out / f"{a.mode}-{target}" / f"split{a.split_seed}-seed{a.seed}"
    return Plan(train, val, test, settings, directory)


def augment_batch(x, y, mode):
    """Shared image/mask coordinates. Operates on the current device."""
    if mode == "none":
        return x, y
    n = len(x)

    def rand():
        return torch.rand(n, device=x.device)

    flip = 1 - 2 * (rand() < 0.5).float()
    if mode == "flip":
        flip = (flip < 0)[:, None, None, None]
        return torch.where(flip, x.flip(-1), x), torch.where(flip, y.flip(-1), y)
    vertical = 1 - 2 * (rand() < 0.5).float()
    affine = (rand() < 0.8).float()
    angle = ((rand() * 3).floor() + 1) * (rand() < 0.5) * math.pi / 2 + (
        rand() - 0.5
    ) * affine * math.pi / 2
    scale = 1 + (rand() - 0.5) * 0.2 * affine
    c, s = angle.cos() / scale, angle.sin() / scale
    tx, ty = [(rand() - 0.5) * 0.24 * affine for _ in range(2)]
    theta = torch.stack(
        [flip * c, -vertical * s, tx, flip * s, vertical * c, ty], 1
    ).view(n, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    # RGB normalized to [-1,1]. Outside is black with background labels.
    x = F.grid_sample(x + 1, grid, align_corners=False) - 1
    y = F.grid_sample(y, grid, mode="nearest", align_corners=False)
    change = (rand() < 0.5).float()
    gain = 1 + (rand() - 0.5) * 0.4 * change
    bias = (rand() - 0.5) * 0.4 * change
    return (x * gain[:, None, None, None] + bias[:, None, None, None]).clamp(-1, 1), y
