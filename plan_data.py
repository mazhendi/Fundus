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

from anatodino import D7_VARIANTS, PLAIN_DECODERS
from fundus_data import pairs
from prepare_six import full_audit

DOFE = {"rim": (2,), "drishti": (1,), "refuge": (3, 4)}

DATASETS = (*DOFE, "origa", "g1020", "chaksu")


@dataclass
class Plan:
    train: list
    validation: list
    test: list
    settings: dict
    directory: Path
    validity: dict | None = None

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


# Table S11 provides counts, not the original patient lists or assignments.
S11 = {
    "rim": (111, 24, 24),
    "drishti": (71, 14, 16),
    "refuge": (840, 180, 180),
    "origa": (455, 97, 98),
    "chaksu": (941, 201, 203),
    "g1020": (714, 153, 153),
}


def grouped_ids(records, mapping):
    """Merge duplicate raw images, duplicate crops and known patient groups."""
    parent = {}
    seen = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in records:
        path = f"{r['dataset']}/ROIs/image/{r['id']}.png"
        if path in parent:
            raise ValueError("Repeated audit path")
        parent[path] = path
        for field in ("sha256", "roi_hash", "patient"):
            if field == "patient":
                if mapping is None or path not in mapping:
                    continue
                label = mapping[path]
            else:
                label = r[field]
            first = seen.setdefault((field, label), path)
            parent[find(path)] = find(first)
    return {path: find(path) for path in parent}


def exact_partition(rows, key, seed, sizes):
    """Fit the known singleton/pair groups into exact S11 quotas."""
    if sum(sizes) != len(rows):
        raise ValueError("Incorrect S11 cohort size")
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    bins = [[], [], []]
    for name in names:
        for batch, limit in zip(bins, sizes):
            if len(batch) + len(groups[name]) <= limit:
                batch.extend(groups[name])
                break
        else:
            raise ValueError("Cannot meet split quotas without breaking groups")
    return bins


def build_plan(a):
    six_path = a.root / "six.json"
    six = (
        json.loads(six_path.read_text(encoding="utf-8")) if six_path.exists() else None
    )
    if (a.root / "audit.csv").exists() and not six:
        raise ValueError("Missing six.json, cannot determine label validity")
    if six and six.get("protocol") not in (None, "full4475"):
        raise ValueError("Unknown six-dataset protocol")
    if six and "audit_sha256" in six and not six.get("protocol"):
        raise ValueError("Missing full cohort protocol")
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

    full = six is not None and six.get("protocol") == "full4475"
    validity = None
    if full:
        records = full_audit(a.root, six)
        groups = grouped_ids(records, mapping)
        validity = {
            a.root / r["dataset"] / "ROIs" / "image" / (r["id"] + ".png"): (
                bool(int(r["oc_valid"])),
                bool(int(r["od_valid"])),
            )
            for r in records
        }

    def key(row):
        name = row[0].relative_to(a.root).as_posix()
        if full:
            if mapping is not None and name not in mapping:
                raise ValueError("Missing patient ID for " + name)
            if name not in groups:
                raise ValueError("Missing audit entry for " + name)
            return groups[name]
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
        rows = cohort(source)
        split_seed = f"{a.split_seed}:{source}"
        if full and mapping is None:
            nval = round(0.15 * len(rows))
            sizes = (len(rows) - nval, nval, 0) if zero else S11[source]
            tr, va, te = exact_partition(rows, key, split_seed, sizes)
        else:
            tr, va, te = partition(rows, key, split_seed, not zero)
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
    if full:

        def counts(rows):
            labels = [validity[p] for p, _ in rows]
            return {
                "images": len(rows),
                "oc": sum(v[0] for v in labels),
                "od": sum(v[1] for v in labels),
                "paired": sum(all(v) for v in labels),
            }

        settings.update(
            protocol="B1-full4475",
            audit_sha256=six["audit_sha256"],
            split_unit="patient+duplicate"
            if mapping is not None
            else "image+duplicate",
            supervision={
                k: counts(rows)
                for k, rows in zip(("train", "validation", "test"), partitions)
            },
        )
        out = a.out / "six4475"
    directory = model_directory(a, settings, out)
    return Plan(train, val, test, settings, directory, validity)


def model_directory(a, settings, out):
    """Attach the model recipe independently of the cohort partition."""
    target = a.target
    if getattr(a, "model", "mit_b2") == "segdino_s":
        from setup_segdino import DINO_REV, SEG_REV

        settings.update(
            model=a.model,
            segdino_revision=SEG_REV,
            dinov3_revision=DINO_REV,
            initialization="random" if a.weights == "random" else "lvd1689m",
        )
        out = out / a.model
        if a.weights == "random":
            out = out / "random"
    elif getattr(a, "model", "mit_b2") == "anatodino_b" and getattr(
        a, "backbone", None
    ) in ("d6", *PLAIN_DECODERS):
        if a.weights != "imagenet":
            raise ValueError("D6/D7/D8/D9 require MiT-B2 ImageNet")
        if a.backbone in ("d7", "d8", "d9") and a.modules != "none":
            raise ValueError("D7/D8/D9 require modules=none")
        settings.update(
            model=a.model,
            backbone=a.backbone,
            modules=a.modules,
            head_weights=[8, 4, 2, 1],
            initialization="mit_b2_imagenet",
            adaptation={
                "spatial": "mit_b2_imagenet",
                "source": "plan_b_mit_b2",
                "semantic": None,
            },
        )
        out = out / a.model / "backbones" / a.backbone
        if a.backbone in D7_VARIANTS:
            if a.backbone == "d7_dwim":
                from d7_dwim import VERSION, adaptation
            elif a.backbone == "d7_abc_v9":
                from d7_abc_v9 import VERSION, adaptation
            elif a.backbone == "d7_abc_v8":
                from d7_abc_v8 import VERSION, adaptation
            elif a.backbone == "d7_abc_v7":
                from d7_abc_v7 import VERSION, adaptation
            elif a.backbone == "d7_abc_v6":
                from d7_abc_v6 import VERSION, adaptation
            elif a.backbone == "d7_abc_v5":
                from d7_abc_v5 import VERSION, adaptation
            elif a.backbone == "d7_abc_v4":
                from d7_abc_v4 import VERSION, adaptation
            elif a.backbone == "d7_abc_v3":
                from d7_abc_v3 import VERSION, adaptation
            elif a.backbone == "d7_abc_v2":
                from d7_abc_v2 import VERSION, adaptation
            else:
                from d7_abc import VERSION, adaptation

            settings["adaptation"].update(adaptation(a.modules))
            out = out / VERSION / a.modules
        elif a.backbone == "d7":
            settings["adaptation"]["decoder"] = "plain_double_conv_512_256_128_64"
            # DS4 intentionally retains the original settings and checkpoint path.
            ds = getattr(a, "d7_ds", None) or "ds4"
            if ds != "ds4":
                depth = {"ds1": 1, "ds2": 2, "ds3": 3}[ds]
                settings["head_weights"] = settings["head_weights"][:depth]
                out = out / "deep_supervision" / ds
            if getattr(a, "d7_ashs", None):
                from d7_ashs import VERSION, protocol

                if ds != "ds4":
                    raise ValueError("ASHS requires all four D7 heads")
                settings["adaptation"]["ashs"] = protocol(a.d7_ashs)
                out = out / VERSION / a.d7_ashs
        elif a.backbone in ("d8", "d9"):
            settings["adaptation"].update(
                decoder="plain_double_conv_512_256_128_64_32",
                head_strides=[2, 8, 16, 32],
            )
            if a.backbone == "d9":
                settings["adaptation"]["stem"] = "rgb_conv3_s2_16_conv3_s1_16_concat"
        elif a.modules != "none":
            settings["adaptation"]["blocks"] = "mdc_rca_nssm_v1"
            out = out / "mdc_rca_nssm_v1" / a.modules
    elif getattr(a, "model", "mit_b2") == "anatodino_b":
        from dino_b14 import SHA256

        settings.update(
            model=a.model,
            modules=a.modules,
            head_weights=[8, 4, 2, 1],
            initialization="random" if a.weights == "random" else "dinov2_vitb14",
            frozen_encoder_sha256=None if a.weights == "random" else SHA256,
        )
        if getattr(a, "backbone", None):
            from dino_b14 import LORA_ALPHA, LORA_RANK
            from spatial_backbones import RESNET_SHA

            if a.modules != "none" or a.weights == "random":
                raise ValueError(
                    "Backbone screen requires pretrained weights and ABC off"
                )
            settings.update(
                backbone=a.backbone,
                adaptation={
                    "d2": {
                        "spatial": "cnn",
                        "lora_qv_blocks": 12,
                        "rank": LORA_RANK,
                        "alpha": LORA_ALPHA,
                    },
                    "d3": {"spatial": "cnn", "unfrozen_blocks": [10, 11, 12]},
                    "d4": {"spatial": "resnet18_imagenet", "sha256": RESNET_SHA},
                    "d5": {"spatial": "mit_b2_imagenet", "source": "plan_b_mit_b2"},
                }[a.backbone],
            )
            out = out / a.model / "backbones" / a.backbone
        else:
            out = out / a.model / a.modules
        if a.weights == "random":
            out = out / "random"
    elif getattr(a, "model", "mit_b2") == "mit_b2_abc":
        settings.update(
            model=a.model,
            head_weights=[8, 4, 2, 1],
            fusion="concat_1x1",
            initialization="random" if a.weights == "random" else "pretrained",
        )
        out = out / a.model
        if a.weights == "random":
            out = out / "random"
    return out / f"{a.mode}-{target}" / f"split{a.split_seed}-seed{a.seed}"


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
