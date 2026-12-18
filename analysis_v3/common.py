"""Shared utilities for analysis_v3 (local analysis; no data leaves the repo)."""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import center_of_mass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/Six4475"
RUNS = ROOT / "runs/plan_b/six4475"

EXPERIMENTS = [
    ("rim", "intra-rim/split1337-seed292"),
    ("origa", "intra-origa/split1337-seed292"),
    ("refuge", "intra-refuge/split1337-seed292"),
    ("g1020", "intra-g1020/split1337-seed292"),
    ("chaksu", "intra-chaksu/split1337-seed292"),
]
POOLED = "pooled_source"
GROUPS = [e for e, _ in EXPERIMENTS] + [POOLED]


def audit_rows():
    with (DATA / "audit.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_validity():
    out = {}
    for r in audit_rows():
        p = DATA / f"{r['dataset']}/ROIs/image/{r['id']}.png"
        out[p] = (bool(int(r["oc_valid"])), bool(int(r["od_valid"])))
    return out


def assign_group_ids():
    """Union-find on raw-image SHA256 and ROI SHA256 within each dataset."""
    rows = audit_rows()
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for r in rows:
        rel = f"{r['dataset']}/ROIs/image/{r['id']}.png"
        find(rel)
        for field in ("sha256", "roi_hash"):
            key = (r["dataset"], field, r[field])
            first = parent.get(("first", key))
            if first is None:
                parent[("first", key)] = rel
            else:
                union(rel, first)
    return {f"{r['dataset']}/ROIs/image/{r['id']}.png": find(f"{r['dataset']}/ROIs/image/{r['id']}.png") for r in rows}


def dice_mask(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 1.0
    return 2.0 * int((a & b).sum()) / denom


def height(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


def centroid(mask):
    if not mask.any():
        return None
    cy, cx = center_of_mass(mask)
    return float(cy), float(cx)


def shift_mask(mask, dy, dx):
    h, w = mask.shape
    out = np.zeros_like(mask)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = mask[sy0:sy1, sx0:sx1]
    return out


class ClusterBoot:
    """Cluster (duplicate-group) percentile bootstrap, B=5000."""

    def __init__(self, group_labels, B=5000, seed=20261218):
        uniq = {g: i for i, g in enumerate(sorted(set(group_labels)))}
        self.g = np.array([uniq[g] for g in group_labels], dtype=int)
        self.m = len(uniq)
        self.B = B
        rng = np.random.default_rng(seed)
        self.idx = rng.integers(0, self.m, size=(B, self.m))
        self.gc = np.bincount(self.g, minlength=self.m).astype(float)

    def boot_means(self, vals):
        vals = np.asarray(vals, dtype=float)
        gs = np.bincount(self.g, weights=vals, minlength=self.m)
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = gs[self.idx].sum(axis=1) / self.gc[self.idx].sum(axis=1)
        return bs

    def mean_ci(self, vals, alpha=0.05):
        vals = np.asarray(vals, dtype=float)
        if len(vals) != len(self.g):
            raise ValueError("ClusterBoot group vector must match values length")
        finite = np.isfinite(vals)
        if not finite.any():
            return None, None, None
        bs = self.boot_means(vals)
        bs = bs[np.isfinite(bs)]
        if not len(bs):
            return float(vals[finite].mean()), None, None
        return float(vals[finite].mean()), float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def boot_for_subset(group_labels, seed=20261218):
    return ClusterBoot(list(group_labels), B=5000, seed=seed)


def ci_for_values(boot, vals, alpha=0.05):
    """Mean and 95% CI using a pre-built ClusterBoot matching the values order."""
    vals = np.asarray(vals, dtype=float)
    finite = np.isfinite(vals)
    if not finite.any():
        return None, None, None
    if not finite.all():
        return boot.mean_ci(vals)
    bs = boot.boot_means(vals)
    bs = bs[np.isfinite(bs)]
    if not len(bs):
        return float(vals.mean()), None, None
    return float(vals.mean()), float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def regression_boot(x, y, group_labels, B=5000, seed=20261218):
    """Vectorized cluster bootstrap for OLS y ~ a + b*x, R^2 and mean bias y-x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    gl = list(group_labels)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    gl = [g for g, k in zip(gl, ok) if k]
    n = len(x)
    if n < 4:
        return None
    boot = ClusterBoot(gl, B=B, seed=seed)
    g = boot.g
    m = boot.m
    N = np.bincount(g, minlength=m).astype(float)
    Sx = np.bincount(g, weights=x, minlength=m)
    Sy = np.bincount(g, weights=y, minlength=m)
    Sxx = np.bincount(g, weights=x * x, minlength=m)
    Syy = np.bincount(g, weights=y * y, minlength=m)
    Sxy = np.bincount(g, weights=x * y, minlength=m)
    idx = boot.idx
    cnt = N[idx].sum(1); sx = Sx[idx].sum(1); sy = Sy[idx].sum(1)
    sxx = Sxx[idx].sum(1); syy = Syy[idx].sum(1); sxy = Sxy[idx].sum(1)

    def stats(count, sx, sy, sxx, syy, sxy):
        den = count * sxx - sx * sx
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (count * sxy - sx * sy) / den
            intercept = (sy - slope * sx) / count
            r2 = (count * sxy - sx * sy) ** 2 / (den * (count * syy - sy * sy))
            bias = (sy - sx) / count
        return slope, intercept, r2, bias

    p = stats(float(n), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum())
    bs, bi, br, bb = stats(cnt, sx, sy, sxx, syy, sxy)

    def ci(arr):
        arr = arr[np.isfinite(arr)]
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))) if len(arr) else (None, None)

    return dict(
        n=int(n),
        slope=float(p[0]), slope_ci=ci(bs),
        intercept=float(p[1]), intercept_ci=ci(bi),
        r2=float(p[2]), r2_ci=ci(br),
        bias=float(p[3]), bias_ci=ci(bb),
        sd_diff=float(np.std(y - x, ddof=1)) if n > 1 else None,
        true_mean=float(x.mean()), pred_mean=float(y.mean()),
    )
