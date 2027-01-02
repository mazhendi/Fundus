"""Training-only anatomical scale-adaptive hierarchical supervision for plain D7."""

import math

import torch
import torch.nn.functional as F

from model import loss

VERSION = "ashs_v1"
NEW = ("e1", "e2", "e3", "e4", "e5")
DIMS = (-2, -1)


def protocol(variant):
    """Fixed before the screen. Persist all target choices in the run fingerprint."""
    if variant not in NEW:
        raise ValueError("E0 is the historical D7 control, expected E1-E5")
    return {
        "version": VERSION,
        "variant": variant,
        "aux_loss": "bce+squared_denominator_dice",
        "threshold_cells": 2.0,
        "temperature_cells": 0.75,
        "fixed_alpha": 0.5,
        "sigma_floor_cells": 0.5,
        "geometry": "area_matched_diagonal_gaussian",
        "nesting": "preserve_od_redistribute_oc" if variant == "e5" else "none",
    }


def _axis_distance(marginal, cells, floor):
    """Use full-resolution pixel centers to retain sub-cell locations."""
    n = marginal.shape[-1]
    pos = (torch.arange(n, device=marginal.device) + 0.5) * (cells / n)
    mass = marginal.sum(-1, keepdim=True).clamp_min(1)
    center = (marginal * pos).sum(-1, keepdim=True) / mass
    var = (marginal * (pos - center).square()).sum(-1, keepdim=True) / mass
    grid = torch.arange(cells, device=marginal.device) + 0.5
    return (grid - center).square() / var.clamp_min(floor**2)


def _geometry(y, q, floor):
    """Solve sum(min(1, scale * Gaussian)) = sum(q), including clipped peaks."""
    h, w = q.shape[-2:]
    dy = _axis_distance(y.sum(-1), h, floor)
    dx = _axis_distance(y.sum(-2), w, floor)
    log_g = (-0.5 * (dy.unsqueeze(-1) + dx.unsqueeze(-2))).flatten(2)
    mass = q.sum(DIMS).unsqueeze(-1)
    # If k largest cells saturate, divide the remaining mass by the tail sum.
    # The largest candidate scale is the first one with a feasible uncapped tail.
    ordered = log_g.sort(descending=True).values
    tail = torch.logcumsumexp(ordered.flip(-1), -1).flip(-1)
    remaining = mass - torch.arange(h * w, device=q.device)
    log_scale = (remaining.clamp_min(0).log() - tail).amax(-1, keepdim=True)
    return (log_g + log_scale).clamp_max(0).exp().view_as(q)


def _nested(t, paired):
    """Leave OD unchanged. Reallocate only excess OC mass into available OD."""
    cup, disc = t.unbind(1)
    clipped = torch.minimum(cup, disc)
    room = disc - clipped
    excess = (cup - clipped).sum(DIMS, keepdim=True)
    fraction = excess / room.sum(DIMS, keepdim=True).clamp_min(1e-8)
    corrected = torch.minimum(disc, clipped + fraction.clamp_max(1) * room)
    return torch.stack((torch.where(paired[:, None, None], corrected, cup), disc), 1)


def _record(stats, key, values, keep):
    totals = torch.stack(((values * keep).sum(), keep.sum()))
    stats[key] = stats.get(key, 0) + totals


@torch.no_grad()
def target(y, valid, size, cfg, *, stats=None, level=None):
    """Return a native-grid target and region coefficient per image and label."""
    y = y.float().masked_fill(~valid[..., None, None], 0)
    h, w = size
    if y.shape[-2] % h or y.shape[-1] % w:
        raise ValueError("ASHS needs integer grid strides")
    q = F.avg_pool2d(y, (y.shape[-2] // h, y.shape[-1] // w))
    mass = q.sum(DIMS, keepdim=True)
    variant = cfg["variant"]
    if variant == "e1":
        return q, torch.ones_like(mass)
    if variant == "e2":
        alpha = torch.full_like(mass, cfg["fixed_alpha"])
    else:
        diameter = 2 * (mass / math.pi).sqrt()
        if variant in ("e4", "e5"):
            concentration = q.square().sum(DIMS, keepdim=True) / mass.clamp_min(1e-8)
            diameter = diameter * concentration
        alpha = (
            (diameter - cfg["threshold_cells"]) / cfg["temperature_cells"]
        ).sigmoid()
    g = _geometry(y, q, cfg["sigma_floor_cells"])
    t = torch.lerp(g, q, alpha).clamp(0, 1)
    if stats is not None and variant in ("e4", "e5"):
        # Fraction of OC mass requiring projection, before E5 corrects it.
        outside = (t[:, 0] - t[:, 1]).relu().sum(DIMS)
        area = t[:, 0].sum(DIMS)
        _record(
            stats,
            f"s{level}_oc_excess_fraction",
            outside / area.clamp_min(1e-8),
            valid.all(1) & (area > 0),
        )
    if variant == "e5":
        t = _nested(t, valid.all(1))
    return t, alpha


def soft_loss(z, t, valid):
    """Squared denominator gives Dice=1 when prediction equals a soft target."""
    p = z.sigmoid()
    bce = F.binary_cross_entropy_with_logits(z, t, reduction="none").mean(DIMS)
    overlap = (2 * (p * t).sum(DIMS) + 1e-6) / (
        p.square().sum(DIMS) + t.square().sum(DIMS) + 1e-6
    )
    return ((bce + 1 - overlap) * valid).sum() / valid.sum().clamp_min(1)


def ashs_loss(logits, y, valid, weights, cfg, stats=None):
    if len(logits) != 4 or list(weights) != [8, 4, 2, 1] or logits[0].shape != y.shape:
        raise ValueError("ASHS requires the four original D7 heads")
    if valid is None:
        valid = torch.ones(y.shape[:2], dtype=torch.bool, device=y.device)
    y = y.float().masked_fill(~valid[..., None, None], 0)
    total = weights[0] * loss(logits[0].float(), y, valid)
    for i, (z, weight) in enumerate(zip(logits[1:], weights[1:]), 1):
        stride = 4 << i
        if tuple(n * stride for n in z.shape[-2:]) != y.shape[-2:]:
            raise ValueError(f"Expected native S{i + 1} logits at stride {stride}")
        t, alpha = target(y, valid, z.shape[-2:], cfg, stats=stats, level=i + 1)
        if stats is not None:
            # Accumulate counts on-device, with separate denominators for partial GT.
            for k, name in enumerate(("oc", "od")):
                key = f"s{i + 1}_{name}_alpha"
                _record(stats, key, alpha[:, k, 0, 0], valid[:, k])
        total = total + weight * soft_loss(z.float(), t, valid)
    return total / sum(weights)
