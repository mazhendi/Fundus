"""Paired validation diagnostics. All per-image data stays in runs/.../private."""

import csv
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from analysis_v2 import cup_error_analysis as v2
from analysis_v3 import mechanism_analysis as v3
from analysis_v3.common import ClusterBoot, centroid, dice_mask, height, regression_boot
from metrics import boundary, measure

CODES = ("d0", "d6")
MAIN = (
    "oc_dice",
    "od_dice",
    "oc_iou",
    "od_iou",
    "oc_assd",
    "od_assd",
    "oc_hd95",
    "od_hd95",
    "vcdr_mae",
    "vcdr_bias",
    "oc_rel_area",
    "oc_abs_rel_area",
    "od_rel_area",
    "od_abs_rel_area",
    "oc_abs_area_px",
    "od_abs_area_px",
    "oc_centroid_px",
    "od_centroid_px",
    "oc_assd_norm_od",
    "oc_hd95_norm_od",
    "oc_over5",
    "oc_under5",
    "od_over5",
    "od_under5",
    "empty_oc",
    "empty_od",
)
ORACLE = ("centroid", "area", "both")


def write_table(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def regions(pred, gt):
    # Same angular sectors as v2. First average within each image for pairing.
    if not pred.any() or not gt.any():
        return {}
    y, x = np.nonzero(boundary(gt))
    cy, cx = centroid(gt)
    angle = np.degrees(np.arctan2(y - cy, x - cx))
    dist = distance_transform_edt(~boundary(pred))[y, x]
    signed = np.where(pred[y, x], -dist, dist)
    result = {}
    for label, center in (("right", 0), ("down", 90), ("left", 180), ("up", 270)):
        m = (angle - center + 45) % 360 < 90
        if m.any():
            result[label + "_abs_px"] = float(dist[m].mean())
            result[label + "_signed_px"] = float(signed[m].mean())
    return result


def diagnostic_metrics(raw, tta, gt, valid):
    oc, od = tta
    pred = np.stack([oc * od >= 0.5, od >= 0.5])
    m = measure(pred, gt, valid)
    for i, name in enumerate(("oc", "od")):
        if not valid[i]:
            m["empty_" + name] = None
            m["pred_" + name + "_height"] = None
            continue
        pr, truth = pred[i], gt[i]
        area = int(truth.sum())
        if not area:
            raise ValueError("Empty valid target: " + name)
        size = int(pr.sum())
        rel = (size - area) / area
        m.update(
            {
                name + "_area": size,
                name + "_abs_area_px": abs(size - area),
                name + "_rel_area": rel,
                name + "_abs_rel_area": abs(rel),
                name + "_over5": int(rel > 0.05),
                name + "_under5": int(rel < -0.05),
                name + "_centroid_px": math.dist(centroid(pr), centroid(truth))
                if size
                else None,
            }
        )
    if not valid[0]:
        return m
    cup = gt[0]
    area = int(cup.sum())
    if valid[1]:
        m["oc_assd_norm_od"] = m["oc_assd"] / height(gt[1])
        m["oc_hd95_norm_od"] = m["oc_hd95"] / height(gt[1])
        if m["od_area"]:
            m["area_cdr"] = m["oc_area"] / m["od_area"]
            m["vertical_cdr"] = height(pred[0]) / height(pred[1])
    m.update(regions(pred[0], cup))
    m["soft_minus_hard_px"] = float((oc * od).sum()) - m["oc_area"]
    m["tta_soft_oc_px"] = float(oc.sum())
    masks = {
        "no_tta": raw[0] >= 0.5,
        "tta_only": oc >= 0.5,
        "ocxod_only": raw[0] * raw[1] >= 0.5,
        "tta_ocxod": pred[0],
    }
    for tag, mask in masks.items():
        m[tag + "_dice"] = dice_mask(mask, cup)
        m[tag + "_rel_area"] = (int(mask.sum()) - area) / area
    for t in v3.THRESHOLDS:
        mask = oc >= t  # v3 isolates OC thresholds, without the OD product.
        key = f"threshold_{t:.2f}"
        m[key + "_dice"] = dice_mask(mask, cup)
        m[key + "_rel_area"] = (int(mask.sum()) - area) / area
    if pred[0].any():
        scaled = v3.scale_mask_to_area(pred[0], area)
        variants = (
            v3.correct_centroid(pred[0], cup),
            scaled,
            v3.correct_centroid(scaled, cup),
        )
        for name, mask in zip(ORACLE, variants):
            values = v3.variant_metrics(mask, cup)
            for k in ("dice", "assd", "hd95"):
                m[f"oracle_{name}_{k}"] = values[k]
                m[f"gain_{name}_{k}"] = (values[k] - m["oc_" + k]) * (
                    1 if k == "dice" else -1
                )
        m["gain_interaction_dice"] = (
            m["gain_both_dice"] - m["gain_centroid_dice"] - m["gain_area_dice"]
        )
        m["residual_dice_error"] = 1 - m["oracle_both_dice"]
    return m


def compare_image(x, gt, flags, maps):
    if set(maps) != set(CODES):
        raise ValueError("Require both D0 and D6")
    r = {"oc_valid": int(flags[0]), "od_valid": int(flags[1])}
    if flags[0]:
        gray = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2] + 1) / 2
        cup = gt[0]
        r.update(
            gt_oc_height=height(cup),
            gt_oc_area=int(cup.sum()),
            contrast=v2.boundary_contrast(gray, cup),
        )
        if all(flags) and gt[1].any():
            r.update(
                gt_area_cdr=int(cup.sum()) / int(gt[1].sum()),
                gt_vertical_cdr=height(cup) / height(gt[1]),
            )
        # Ground-truth perturbations are model independent; compute only once.
        outside, inside = distance_transform_edt(~cup), distance_transform_edt(cup)
        for k in v2.SCALES:
            r[f"dilate_{k}"] = v2.dice_bool(outside <= k, cup)
            r[f"erode_{k}"] = v2.dice_bool(inside > k, cup)
            r[f"shift_{k}"] = np.mean(
                [
                    v2.dice_bool(v2.shift_mask(cup, dy * k, dx * k), cup)
                    for _, dy, dx in v2.DIRS
                ]
            )
    for code in CODES:
        r[code] = diagnostic_metrics(*maps[code], gt, flags)
    return r


def finite(x):
    return x is not None and np.isfinite(x)


def paired_values(rows, key):
    pairs = [r for r in rows if all(finite(r[c].get(key)) for c in CODES)]
    values = np.array([[r[c][key] for r in pairs] for c in CODES], dtype=float)
    return pairs, values


def per_image(r):
    row = {k: v for k, v in r.items() if k not in CODES and k != "group"}
    for k in sorted(r["d0"].keys() | r["d6"].keys()):
        a, b = r["d0"].get(k), r["d6"].get(k)
        row.update(
            {
                "d0_" + k: a,
                "d6_" + k: b,
                "delta_" + k: float(b) - float(a) if finite(a) and finite(b) else None,
            }
        )
    return row


def quartiles(rows):
    # v2 tie-break by relative path. Only GT determines the shared strata.
    valid = sorted(
        (r for r in rows if r["oc_valid"]),
        key=lambda r: (r["gt_oc_height"], r["image"]),
    )
    if len(valid) >= 4:
        for i, idx in enumerate(np.array_split(np.arange(len(valid)), 4), 1):
            yield f"Q{i}", [valid[j] for j in idx]


def paired_stats(label, rows, keys, repeats, seed):
    # Resample paired differences, not two model means independently. For
    # partially labelled images the same draws contribute to every defined metric.
    boot = ClusterBoot([r["group"] for r in rows], B=repeats, seed=seed)
    weights = np.zeros((repeats, boot.m), dtype=np.float64)
    np.add.at(weights, (np.arange(repeats)[:, None], boot.idx), 1)
    weights = weights[:, boot.g]
    total = weights.sum(axis=1)
    table = []
    draws = {}
    for k in keys:
        data = np.array([[r[c].get(k) for r in rows] for c in CODES], dtype=float)
        ok = np.isfinite(data).all(axis=0)
        if not ok.any():
            continue
        a, b = data[:, ok]
        delta = b - a
        denom = total if ok.all() else np.einsum("ij,j->i", weights, ok)
        draws[k] = np.divide(
            np.einsum("ij,j->i", weights, np.where(ok, data[1] - data[0], 0.0)),
            denom,
            out=np.full(repeats, np.nan),
            where=denom > 0,
        )
        lo, hi = np.nanpercentile(draws[k], [2.5, 97.5])
        table.append(
            {
                "dataset": label,
                "metric": k,
                "n": len(a),
                "d0": a.mean(),
                "d6": b.mean(),
                "delta": delta.mean(),
                "lo95": lo,
                "hi95": hi,
                "positive": int((delta > 0).sum()),
                "negative": int((delta < 0).sum()),
                "tied": int((delta == 0).sum()),
            }
        )
    if "oc_dice" in draws and "od_dice" in draws:
        # Keep Plan B's separately masked OC and OD denominators.
        draws["mean_dice"] = (draws["oc_dice"] + draws["od_dice"]) / 2
        lo, hi = np.nanpercentile(draws["mean_dice"], [2.5, 97.5])
        components = [r for r in table if r["metric"] in ("oc_dice", "od_dice")]
        table.append(
            dict(
                dataset=label,
                metric="mean_dice",
                n=None,
                lo95=lo,
                hi95=hi,
                **{
                    k: np.mean([r[k] for r in components])
                    for k in ("d0", "d6", "delta")
                },
            )
        )
    return table, draws


def macro(label, sets):
    # Each dataset receives equal weight; each has an independent bootstrap stream.
    table = []
    for k in sorted(set.intersection(*(set(draws) for _, draws in sets))):
        entries = [next(r for r in rows if r["metric"] == k) for rows, _ in sets]
        lo, hi = np.nanpercentile(
            np.mean([draws[k] for _, draws in sets], axis=0), [2.5, 97.5]
        )
        table.append(
            dict(
                dataset=label,
                metric=k,
                n=None,
                lo95=lo,
                hi95=hi,
                **{c: np.mean([r[c] for r in entries]) for c in ("d0", "d6", "delta")},
            )
        )
    return table


def calibration(label, rows, repeats):
    results = []
    for key in ("oc_area", "oc_height", "area_cdr", "vertical_cdr"):
        pred = "pred_oc_height" if key == "oc_height" else key
        pairs = [
            r
            for r in rows
            if finite(r.get("gt_" + key)) and all(finite(r[c].get(pred)) for c in CODES)
        ]
        x = np.array([r["gt_" + key] for r in pairs], dtype=float)
        if len(x) < 4 or not x.std():
            continue
        for c in CODES:
            fit = regression_boot(
                x, [r[c][pred] for r in pairs], [r["group"] for r in pairs], B=repeats
            )
            results.append(
                {
                    "dataset": label,
                    "model": c,
                    "measure": key,
                    "n": len(pairs),
                    "slope": fit["slope"],
                    "slope_low": fit["slope_ci"][0],
                    "slope_high": fit["slope_ci"][1],
                    "intercept": fit["intercept"],
                    "r2": fit["r2"],
                    "bias": fit["bias"],
                    "loa_low": fit["bias"] - 1.96 * fit["sd_diff"],
                    "loa_high": fit["bias"] + 1.96 * fit["sd_diff"],
                }
            )
    return results


def report(records, dest, repeats=5000):
    private = dest / "private"
    private.mkdir(mode=0o700)
    groups = {
        ds: [r for r in records if r["dataset"] == ds]
        for ds in sorted({r["dataset"] for r in records})
    }
    sources = [r for r in records if r["dataset"] != "drishti"]
    if len({r["image"] for r in records}) != len(records):
        raise ValueError("Duplicate validation path")
    primary, scales, cal, contrast, perturb, diagnostics = [], [], [], [], [], []
    sets = []
    keys = (
        *MAIN,
        *(f"{s}_{v}_px" for s in v2.REGIONS for v in ("abs", "signed")),
        *(
            f"{mode}_{kind}_{k}"
            for mode in ("oracle", "gain")
            for kind in ORACLE
            for k in ("dice", "assd", "hd95")
        ),
        "gain_interaction_dice",
        "residual_dice_error",
        "soft_minus_hard_px",
    )
    for i, (ds, rows) in enumerate(groups.items()):
        stats = paired_stats(ds, rows, keys, repeats, 292 + i)
        sets.append(stats)
        primary.extend(stats[0])
        for q, chunk in quartiles(rows):
            for r in chunk:
                r["quartile"] = q
    primary.extend(macro("six_macro", sets))
    for i, (ds, rows) in enumerate(
        {**groups, "pooled_source": sources, "pooled_six": records}.items()
    ):
        if not rows:
            continue
        if ds not in groups:
            primary.extend(paired_stats(ds, rows, keys, repeats, 320 + i)[0])
        cal.extend(calibration(ds, rows, repeats))
        valid = [r for r in rows if r["oc_valid"]]
        for key in ("oc_dice", "oc_assd", "oc_hd95"):
            pairs, data = paired_values(
                [r for r in valid if finite(r.get("contrast"))], key
            )
            for code, y in zip(CODES, data):
                contrast.append(
                    {
                        "dataset": ds,
                        "model": code,
                        "metric": key,
                        "n": len(pairs),
                        "partial_r": v2.partial_corr(
                            [r["contrast"] for r in pairs],
                            y,
                            [r["gt_oc_height"] for r in pairs],
                        ),
                    }
                )
        for op in ("dilate", "erode", "shift"):
            for k in v2.SCALES:
                if valid:
                    perturb.append(
                        {
                            "dataset": ds,
                            "operation": op,
                            "pixels": k,
                            "n": len(valid),
                            "gt_dice": np.mean([r[f"{op}_{k}"] for r in valid]),
                        }
                    )
        for q, subset in [("ALL", valid), *quartiles(rows)]:
            if not subset:
                continue
            if q != "ALL":
                stats, _ = paired_stats(
                    ds, subset, MAIN, repeats, 800 + 10 * i + int(q[-1])
                )
                scales.extend(
                    dict(
                        r,
                        quartile=q,
                        height_min=min(t["gt_oc_height"] for t in subset),
                        height_max=max(t["gt_oc_height"] for t in subset),
                    )
                    for r in stats
                )
            for tag in [*v3.CONFIGS, *(f"threshold_{t:.2f}" for t in v3.THRESHOLDS)]:
                _, dice = paired_values(subset, tag + "_dice")
                _, area = paired_values(subset, tag + "_rel_area")
                diagnostics.append(
                    {
                        "dataset": ds,
                        "quartile": q,
                        "config": tag,
                        "n": len(subset),
                        "d0_dice": dice[0].mean(),
                        "d6_dice": dice[1].mean(),
                        "delta_dice": (dice[1] - dice[0]).mean(),
                        "d0_area_bias": area[0].mean(),
                        "d6_area_bias": area[1].mean(),
                    }
                )
    write_summary(dest, primary, scales, repeats)
    write_table(private / "per_image.csv", [per_image(r) for r in records])
    write_table(dest / "paired.csv", primary)
    write_table(dest / "cup_quartiles.csv", scales)
    write_table(dest / "calibration.csv", cal)
    write_table(dest / "partial_correlations.csv", contrast)
    write_table(dest / "perturbations.csv", perturb)
    write_table(dest / "inference_diagnostics.csv", diagnostics)


def write_summary(dest, primary, scales, repeats):
    lines = [
        "# D6 vs D0 · validation only",
        "",
        (
            "Split 1337, training seed 292. Differences are D6 − D0 in native units. "
            f"Intervals use {repeats} paired bootstrap draws grouped by duplicate images. "
            "They do not quantify training-seed or split uncertainty."
        ),
        "",
        (
            "Mean Dice averages the separately masked OC and OD means. "
            "six_macro weights datasets equally. pooled_source excludes Drishti. "
            "Pooled rows weight images equally."
        ),
    ]

    def section(title, rows, keys):
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| Cohort | Metric | Pairs | D0 | D6 | Difference | 95% interval |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            if row["metric"] not in keys:
                continue
            label = row["dataset"] + " " + row.get("quartile", "")
            lines.append(
                f"| {label} | {row['metric']} | {row['n'] or '—'} | "
                f"{row['d0']:.6f} | {row['d6']:.6f} | {row['delta']:+.6f} | "
                f"[{row['lo95']:+.6f}, {row['hi95']:+.6f}] |"
            )

    section("Dice · higher is better", primary, ("oc_dice", "od_dice", "mean_dice"))
    section(
        "Boundary and vCDR errors · lower is better",
        primary,
        ("oc_assd", "oc_hd95", "od_assd", "od_hd95", "vcdr_mae"),
    )
    section(
        "Cup size · Q1 smallest, Q4 largest",
        [
            r
            for r in scales
            if r["dataset"] == "pooled_six" and r["quartile"] in ("Q1", "Q4")
        ],
        (
            "oc_dice",
            "oc_rel_area",
            "oc_abs_rel_area",
            "oc_centroid_px",
            "oc_assd",
            "vcdr_mae",
        ),
    )
    lines.extend(
        [
            "",
            (
                "Positive relative area means oversegmentation. "
                "Oracle corrections use the ground truth for diagnosis only. "
                "Larger oracle gains indicate more room for correction."
            ),
        ]
    )
    section(
        "Diagnostic correction gains",
        primary,
        (
            "gain_area_dice",
            "gain_centroid_dice",
            "gain_both_dice",
            "residual_dice_error",
        ),
    )
    (dest / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
