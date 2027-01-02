"""analysis_v3 mechanism validation experiments (validation sets only).

Uses saved raw/TTA probability maps for the 620 OC-valid validation samples of
the five source-dataset single-library models. No training, no architecture
change, no test-set access. Cluster bootstrap (5000 replicates, duplicate
groups resampled together) is used for every reported confidence interval.

Aggregate CSVs / Markdown / plots are written to analysis_v3/ (safe to commit).
Probability maps, per-image details and identity links stay under private/
(git-ignored).
"""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import (  # noqa: E402
    DATA, EXPERIMENTS, GROUPS, POOLED, ClusterBoot, centroid, dice_mask,
    height, load_validity, regression_boot, shift_mask,
)
from metrics import region  # noqa: E402

OUT = HERE
PRIVATE = OUT / "private"
PROBS = PRIVATE / "prob_maps"
THRESHOLDS = [round(0.20 + 0.05 * i, 2) for i in range(13)]
CONFIGS = ["no_tta", "tta_only", "ocxod_only", "tta_ocxod"]
CFG_LABEL = {
    "no_tta": "No TTA",
    "tta_only": "TTA only",
    "ocxod_only": "OCxOD only",
    "tta_ocxod": "TTA+OCxOD",
}
VARIANTS = ["baseline", "centroid", "area", "both"]
VAR_LABEL = {
    "baseline": "Baseline",
    "centroid": "Centroid aligned",
    "area": "Area scaled",
    "both": "Centroid+area",
}
MEASURES = [
    ("cup_area", "pred_cup_area", "true_cup_area", "Cup area (px)"),
    ("cup_height", "pred_cup_height", "true_cup_height", "Cup height (px)"),
    ("area_cdr", "pred_area_cdr", "true_area_cdr", "Area CDR"),
    ("vertical_cdr", "pred_vertical_cdr", "true_vertical_cdr", "Vertical CDR"),
]

_boot_counter = [0]


def new_boot(groups):
    _boot_counter[0] += 1
    b = ClusterBoot(list(groups), B=5000, seed=20261218 + _boot_counter[0] * 97)
    b.labels = list(groups)
    return b


def mean_ci_boot(vals, boot):
    vals = np.asarray(vals, dtype=float)
    ok = np.isfinite(vals)
    if ok.all():
        return boot.mean_ci(vals)
    if not ok.any():
        return None, None, None
    gl = [g for g, k in zip(boot.labels, ok) if k]
    b2 = new_boot(gl)
    return b2.mean_ci(vals[ok])


def safe(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    return v


def scale_mask_to_area(mask, target_area):
    area = int(mask.sum())
    if area == 0 or target_area <= 0 or area == target_area:
        return mask.copy()
    s = math.sqrt(target_area / area)
    cy, cx = centroid(mask)
    H, W = mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    src_y = cy + (yy - cy) / s
    src_x = cx + (xx - cx) / s
    vals = map_coordinates(mask.astype(np.float32), [src_y, src_x], order=1, mode="constant", cval=0.0)
    flat = vals.ravel()
    k = int(min(target_area, flat.size))
    idx = np.argpartition(flat, -k)[-k:]
    out = np.zeros(flat.size, dtype=bool)
    out[idx] = True
    return out.reshape(mask.shape)


def correct_centroid(pred, gt):
    cp = centroid(pred)
    cg = centroid(gt)
    if cp is None or cg is None:
        return pred.copy()
    dy = int(round(cg[0] - cp[0]))
    dx = int(round(cg[1] - cp[1]))
    return shift_mask(pred, dy, dx)


def variant_metrics(mask, gt):
    reg = region(mask, gt)
    cp, cg = centroid(mask), centroid(gt)
    co = float(math.hypot(cp[0] - cg[0], cp[1] - cg[1])) if cp is not None else None
    ga = int(gt.sum())
    area = int(mask.sum())
    rel = abs(area - ga) / ga if ga else None
    return {
        "dice": float(reg["dice"]),
        "assd": float(reg["assd"]),
        "hd95": float(reg["hd95"]),
        "centroid_offset_px": co,
        "abs_rel_area_error": float(rel) if rel is not None else None,
        "area": area,
    }


def add_quartile(records, field):
    ordered = sorted(records, key=lambda r: (r["gt_oc_height"], r["anon_id"]))
    if len(ordered) < 4:
        for r in ordered:
            r[field] = "Q1"
        return
    for i, idx in enumerate(np.array_split(np.arange(len(ordered)), 4)):
        for j in idx:
            ordered[j][field] = f"Q{i + 1}"


def read_samples():
    with (PRIVATE / "sample_index.csv").open(encoding="utf-8", newline="") as f:
        idx = list(csv.DictReader(f))
    assert len(idx) == 620, len(idx)
    records = []
    for row in idx:
        raw = np.load(PROBS / f"{row['anon_id']}.npz")
        raw_prob = raw["raw_prob"].astype(np.float32)
        tta_prob = raw["tta_prob"].astype(np.float32)
        image_rel = row["image"]
        mask_path = DATA / image_rel.replace("/ROIs/image/", "/ROIs/mask/")
        with Image.open(mask_path) as im:
            lab = np.array(im.convert("L").resize((int(row["grid"]), int(row["grid"])), Image.Resampling.NEAREST))
        oc_valid = bool(int(row["oc_valid"]))
        od_valid = bool(int(row["od_valid"]))
        gt_oc = lab <= 50
        gt_od = (lab <= 200) if od_valid else np.zeros_like(gt_oc)
        if not oc_valid:
            continue
        gt_cup_area = int(gt_oc.sum())
        gt_od_area = int(gt_od.sum())
        gt_oc_h = height(gt_oc)
        gt_od_h = height(gt_od) if od_valid else 0
        rec = {
            "anon_id": row["anon_id"],
            "experiment": row["experiment"],
            "image": image_rel,
            "group_id": row["group_id"],
            "oc_valid": int(oc_valid),
            "od_valid": int(od_valid),
            "gt_cup_area": gt_cup_area,
            "gt_od_area": gt_od_area,
            "gt_oc_height": gt_oc_h,
            "gt_od_height": gt_od_h,
            "gt_cdr_vertical": (gt_oc_h / gt_od_h) if od_valid and gt_od_h > 0 else None,
            "gt_cdr_area": (gt_cup_area / gt_od_area) if od_valid and gt_od_area > 0 else None,
        }
        # Four configs
        raw_oc, raw_od = raw_prob[0], raw_prob[1]
        tta_oc, tta_od = tta_prob[0], tta_prob[1]
        masks = {
            "no_tta": (raw_oc >= 0.5, raw_od >= 0.5),
            "tta_only": (tta_oc >= 0.5, tta_od >= 0.5),
            "ocxod_only": ((raw_oc * raw_od) >= 0.5, raw_od >= 0.5),
            "tta_ocxod": ((tta_oc * tta_od) >= 0.5, tta_od >= 0.5),
        }
        rec["configs"] = {}
        for cfg, (poc, pod) in masks.items():
            reg = region(poc, gt_oc)
            area = int(poc.sum())
            pred_cup_h = height(poc)
            pred_od_h = height(pod)
            vcdr = None
            if od_valid and gt_od_h > 0 and pred_od_h > 0 and rec["gt_cdr_vertical"] is not None:
                vcdr = abs(pred_cup_h / pred_od_h - rec["gt_cdr_vertical"])
            rec["configs"][cfg] = {
                "oc_dice": float(reg["dice"]),
                "oc_assd": float(reg["assd"]),
                "oc_hd95": float(reg["hd95"]),
                "vcdr_mae": float(vcdr) if vcdr is not None else None,
                "signed_area_px": int(area - gt_cup_area),
                "signed_rel_area": float((area - gt_cup_area) / gt_cup_area),
            }
        # Threshold sweep: TTA probabilities, OD threshold fixed 0.5 (independent OC threshold)
        rec["thresholds"] = []
        for t in THRESHOLDS:
            pt = tta_oc >= t
            area = int(pt.sum())
            rel = (area - gt_cup_area) / gt_cup_area
            rec["thresholds"].append({
                "threshold": t,
                "dice": float(dice_mask(pt, gt_oc)),
                "signed_area_px": int(area - gt_cup_area),
                "signed_rel_area": float(rel),
                "over5": int(rel > 0.05),
                "under5": int(rel < -0.05),
            })
        # Standard prediction for regression / soft area / correction
        std_oc, std_od = masks["tta_ocxod"]
        pred_cup_area = int(std_oc.sum())
        pred_cup_h = height(std_oc)
        pred_od_area = int(std_od.sum())
        pred_od_h = height(std_od)
        rec["true_measures"] = {
            "true_cup_area": gt_cup_area,
            "true_cup_height": gt_oc_h,
            "true_area_cdr": rec["gt_cdr_area"],
            "true_vertical_cdr": rec["gt_cdr_vertical"],
        }
        rec["pred_measures"] = {
            "pred_cup_area": pred_cup_area,
            "pred_cup_height": pred_cup_h,
            "pred_area_cdr": (pred_cup_area / pred_od_area) if od_valid and pred_od_area > 0 else None,
            "pred_vertical_cdr": (pred_cup_h / pred_od_h) if od_valid and pred_od_h > 0 else None,
        }
        rec["soft_areas"] = {
            "soft_area_oc_tta": float(tta_oc.sum()),
            "soft_area_final": float((tta_oc * tta_od).sum()),
            "binary_area": pred_cup_area,
        }
        # Ideal corrections
        area_scaled = scale_mask_to_area(std_oc, gt_cup_area)
        cent_only = correct_centroid(std_oc, gt_oc)
        both = correct_centroid(area_scaled, gt_oc)
        rec["variants"] = {
            "baseline": variant_metrics(std_oc, gt_oc),
            "centroid": variant_metrics(cent_only, gt_oc),
            "area": variant_metrics(area_scaled, gt_oc),
            "both": variant_metrics(both, gt_oc),
        }
        records.append(rec)
    return records


def main():
    OUT.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)
    records = read_samples()
    assert len(records) == 620, len(records)
    for exp in [e for e, _ in EXPERIMENTS]:
        add_quartile([r for r in records if r["experiment"] == exp], "quartile_exp")
    add_quartile(records, "quartile_pooled")

    def group_records(exp):
        return records if exp == POOLED else [r for r in records if r["experiment"] == exp]

    def group_labels(recs, pooled):
        if pooled:
            return [r["experiment"] + ":" + r["group_id"] for r in recs]
        return [r["group_id"] for r in recs]

    # ---------------- 1. Config comparison ----------------
    overall_rows = []
    scale_rows = []
    for exp in GROUPS:
        recs = group_records(exp)
        groups = group_labels(recs, exp == POOLED)
        boot = new_boot(groups)
        for cfg in CONFIGS:
            row = {"experiment": exp, "config": cfg, "n": len(recs)}
            for metric in ["oc_dice", "oc_assd", "oc_hd95", "vcdr_mae", "signed_area_px", "signed_rel_area"]:
                vals = [r["configs"][cfg][metric] for r in recs]
                m, lo, hi = mean_ci_boot(vals, boot)
                row[f"{metric}_mean"] = safe(m)
                row[f"{metric}_ci_low"] = safe(lo)
                row[f"{metric}_ci_high"] = safe(hi)
            overall_rows.append(row)
        qfield = "quartile_pooled" if exp == POOLED else "quartile_exp"
        for q in ("Q1", "Q2", "Q3", "Q4"):
            sub = [r for r in recs if r[qfield] == q]
            sgroups = group_labels(sub, exp == POOLED)
            sboot = new_boot(sgroups)
            for cfg in CONFIGS:
                row = {"experiment": exp, "config": cfg, "quartile": q, "n": len(sub)}
                for metric in ("signed_area_px", "signed_rel_area"):
                    vals = [r["configs"][cfg][metric] for r in sub]
                    m, lo, hi = mean_ci_boot(vals, sboot)
                    row[f"{metric}_mean"] = safe(m)
                    row[f"{metric}_ci_low"] = safe(lo)
                    row[f"{metric}_ci_high"] = safe(hi)
                scale_rows.append(row)
    def write_csv(name, rows):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    write_csv("config_comparison_overall.csv", overall_rows)
    write_csv("config_comparison_scale_groups.csv", scale_rows)

    # Plot config comparison overall
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    metrics_plot = [("oc_dice", "Validation OC Dice"), ("oc_assd", "OC ASSD (px)"),
                    ("oc_hd95", "OC HD95 (px)"), ("vcdr_mae", "vCDR MAE")]
    look_o = {(r["experiment"], r["config"]): r for r in overall_rows}
    xpos = np.arange(len(GROUPS)); wbar = 0.2
    cols = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    for ax, (metric, ylabel) in zip(axes.flat, metrics_plot):
        for ci, cfg in enumerate(CONFIGS):
            vals = [look_o[(e, cfg)][f"{metric}_mean"] or 0 for e in GROUPS]
            lo = [look_o[(e, cfg)][f"{metric}_ci_low"] for e in GROUPS]
            hi = [look_o[(e, cfg)][f"{metric}_ci_high"] for e in GROUPS]
            yerr = np.array([[0 if (v is None or l is None) else max(0, v - l) for v, l in zip(vals, lo)],
                             [0 if (v is None or h is None) else max(0, h - v) for v, h in zip(vals, hi)]])
            ax.bar(xpos + (ci - 1.5) * wbar, vals, wbar, label=CFG_LABEL[cfg], color=cols[ci], yerr=yerr, capsize=2)
        ax.set_xticks(xpos, GROUPS, rotation=20, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(ylabel, fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Inference configuration comparison (5 source validation sets, 620 OC-valid samples)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "config_comparison.png", dpi=140)
    plt.close(fig)

    # Plot scale-group signed relative area error across configs
    look_s = {(r["experiment"], r["config"], r["quartile"]): r for r in scale_rows}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, exp in zip(axes.flat, GROUPS):
        for ci, cfg in enumerate(CONFIGS):
            vals = [look_s[(exp, cfg, q)]["signed_rel_area_mean"] for q in ("Q1", "Q2", "Q3", "Q4")]
            ax.plot(["Q1", "Q2", "Q3", "Q4"], vals, marker="o", color=cols[ci], label=CFG_LABEL[cfg])
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(exp, fontsize=10)
        ax.set_ylabel("Mean signed relative area error")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Signed relative cup-area error by cup-height quartile and configuration", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "config_scale_signed_error.png", dpi=140)
    plt.close(fig)

    # ---------------- 2. Threshold sweep ----------------
    thresh_rows = []
    optimal_rows = []
    for exp in GROUPS:
        recs = group_records(exp)
        qfield = "quartile_pooled" if exp == POOLED else "quartile_exp"
        for q in ("ALL", "Q1", "Q2", "Q3", "Q4"):
            sub = recs if q == "ALL" else [r for r in recs if r[qfield] == q]
            sgroups = group_labels(sub, exp == POOLED)
            sboot = new_boot(sgroups)
            exp_rows = []
            for ti, t in enumerate(THRESHOLDS):
                row = {"experiment": exp, "quartile": q, "threshold": t, "n": len(sub)}
                for key in ("dice", "signed_area_px", "signed_rel_area", "over5", "under5"):
                    vals = [r["thresholds"][ti][key] for r in sub]
                    m, lo, hi = mean_ci_boot(vals, sboot)
                    row[f"{key}_mean"] = safe(m)
                    row[f"{key}_ci_low"] = safe(lo)
                    row[f"{key}_ci_high"] = safe(hi)
                exp_rows.append(row)
                thresh_rows.append(row)
            best = max(exp_rows, key=lambda r: r["dice_mean"])
            # default reference at 0.50
            ref = next(r for r in exp_rows if abs(r["threshold"] - 0.5) < 1e-9)
            optimal_rows.append({
                "experiment": exp, "quartile": q, "n": best["n"],
                "optimal_threshold_diagnostic_only": best["threshold"],
                "dice_at_optimal": best["dice_mean"],
                "dice_ci_low": best["dice_ci_low"], "dice_ci_high": best["dice_ci_high"],
                "dice_at_0.50": ref["dice_mean"],
                "dice_gain_vs_0.50": best["dice_mean"] - ref["dice_mean"],
                "signed_rel_area_at_optimal": best["signed_rel_area_mean"],
                "over5_rate_at_optimal": best["over5_mean"],
                "under5_rate_at_optimal": best["under5_mean"],
                "over5_rate_at_0.50": ref["over5_mean"],
                "under5_rate_at_0.50": ref["under5_mean"],
            })
    write_csv("threshold_scan.csv", thresh_rows)
    write_csv("threshold_optimal_by_group.csv", optimal_rows)

    look_t = {(r["experiment"], r["quartile"], r["threshold"]): r for r in thresh_rows}
    # Threshold response: Dice
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    qcolors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    for ax, exp in zip(axes.flat, GROUPS):
        for qi, q in enumerate(("Q1", "Q2", "Q3", "Q4")):
            ys = [look_t[(exp, q, t)]["dice_mean"] for t in THRESHOLDS]
            ax.plot(THRESHOLDS, ys, marker="o", ms=3, color=qcolors[qi], label=q)
            opt = next(r for r in optimal_rows if r["experiment"] == exp and r["quartile"] == q)
            ax.scatter([opt["optimal_threshold_diagnostic_only"]], [opt["dice_at_optimal"]], color=qcolors[qi], edgecolor="black", zorder=5)
        ax.set_title(exp, fontsize=10)
        ax.set_xlabel("OC probability threshold (OD fixed 0.50)"); ax.set_ylabel("OC Dice")
        ax.set_xticks(THRESHOLDS[::2]); ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Threshold response of OC Dice by cup-height quartile (dots: group-optimal diagnostic thresholds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_dice_curves.png", dpi=140)
    plt.close(fig)

    # Threshold response: signed relative area error
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, exp in zip(axes.flat, GROUPS):
        for qi, q in enumerate(("Q1", "Q2", "Q3", "Q4")):
            ys = [look_t[(exp, q, t)]["signed_rel_area_mean"] for t in THRESHOLDS]
            ax.plot(THRESHOLDS, ys, marker="o", ms=3, color=qcolors[qi], label=q)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(exp, fontsize=10)
        ax.set_xlabel("OC probability threshold (OD fixed 0.50)"); ax.set_ylabel("Mean signed relative area error")
        ax.set_xticks(THRESHOLDS[::2]); ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Threshold response of signed relative cup-area error by quartile", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_signed_error_curves.png", dpi=140)
    plt.close(fig)

    # Threshold response: Q1 over-seg and Q4 under-seg rates
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, exp in zip(axes.flat, GROUPS):
        for q, key, ls, color, label in [
            ("Q1", "over5_mean", "-", "tab:red", "Q1 over-seg (>5%)"),
            ("Q1", "under5_mean", "--", "tab:red", "Q1 under-seg (<-5%)"),
            ("Q4", "over5_mean", "-", "tab:blue", "Q4 over-seg (>5%)"),
            ("Q4", "under5_mean", "--", "tab:blue", "Q4 under-seg (<-5%)"),
        ]:
            ys = [look_t[(exp, q, t)][key] for t in THRESHOLDS]
            ax.plot(THRESHOLDS, ys, linestyle=ls, color=color, marker="o", ms=2, label=label)
        ax.set_title(exp, fontsize=10)
        ax.set_xlabel("OC probability threshold (OD fixed 0.50)"); ax.set_ylabel("Rate")
        ax.set_ylim(-0.02, 1.02); ax.set_xticks(THRESHOLDS[::2]); ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Threshold effect on small-cup (Q1) over-segmentation and large-cup (Q4) under-segmentation", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_over_under_rates.png", dpi=140)
    plt.close(fig)

    # ---------------- 3. Regression / Bland-Altman / soft area ----------------
    reg_rows = []
    ba_data = {}  # (measure, exp) -> (x_true, y_pred)
    for exp in GROUPS:
        recs = group_records(exp)
        groups = group_labels(recs, exp == POOLED)
        for mi, (mname, pk, tk, label) in enumerate(MEASURES):
            x = [r["true_measures"][tk] if r["true_measures"][tk] is not None else np.nan for r in recs]
            y = [r["pred_measures"][pk] if r["pred_measures"][pk] is not None else np.nan for r in recs]
            st = regression_boot(x, y, groups, B=5000, seed=20261218 + mi * 13 + len(reg_rows))
            ba_data[(mname, exp)] = (np.array(x, dtype=float), np.array(y, dtype=float))
            if st is None:
                continue
            row = {
                "experiment": exp, "measure": mname, "measure_label": label, "n": st["n"],
                "slope": st["slope"], "slope_ci_low": st["slope_ci"][0], "slope_ci_high": st["slope_ci"][1],
                "intercept": st["intercept"], "intercept_ci_low": st["intercept_ci"][0], "intercept_ci_high": st["intercept_ci"][1],
                "r2": st["r2"], "r2_ci_low": st["r2_ci"][0], "r2_ci_high": st["r2_ci"][1],
                "mean_bias": st["bias"], "mean_bias_ci_low": st["bias_ci"][0], "mean_bias_ci_high": st["bias_ci"][1],
                "sd_diff": st["sd_diff"],
                "loa_lower": st["bias"] - 1.96 * st["sd_diff"] if st["sd_diff"] is not None else None,
                "loa_upper": st["bias"] + 1.96 * st["sd_diff"] if st["sd_diff"] is not None else None,
                "true_mean": st["true_mean"], "pred_mean": st["pred_mean"],
            }
            ok = np.isfinite(np.array(x, dtype=float)) & np.isfinite(np.array(y, dtype=float))
            if ok.sum() > 2:
                row["pearson_r"] = float(pearsonr(np.array(x)[ok], np.array(y)[ok])[0])
                row["spearman_rho"] = float(spearmanr(np.array(x)[ok], np.array(y)[ok])[0])
            else:
                row["pearson_r"] = row["spearman_rho"] = None
            reg_rows.append(row)
    write_csv("regression_bland_altman.csv", reg_rows)

    # scatter / Bland-Altman figures per measure
    for mname, pk, tk, label in MEASURES:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, exp in zip(axes.flat, GROUPS):
            x, y = ba_data[(mname, exp)]
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            ax.scatter(x, y, s=10, alpha=0.6)
            if len(x) >= 3:
                lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
                ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="identity")
                co = np.polyfit(x, y, 1)
                xs = np.linspace(lo, hi, 50)
                ax.plot(xs, co[0] * xs + co[1], "r-", lw=1.3, label="OLS fit")
            ax.set_title(exp, fontsize=10)
            ax.set_xlabel("True " + label); ax.set_ylabel("Predicted " + label)
            ax.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Predicted vs true {label} (standard TTA+OCxOD prediction)", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"reg_scatter_{mname}.png", dpi=130)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        rlook = {r["experiment"]: r for r in reg_rows if r["measure"] == mname}
        for ax, exp in zip(axes.flat, GROUPS):
            x, y = ba_data[(mname, exp)]
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            mean_xy = (x + y) / 2
            diff = y - x
            ax.scatter(mean_xy, diff, s=10, alpha=0.6, color="tab:purple")
            r = rlook.get(exp)
            if r:
                ax.axhline(r["mean_bias"], color="red", lw=1.2, label=f"bias={r['mean_bias']:.2f}")
                ax.axhline(r["loa_lower"], color="gray", linestyle="--", lw=1, label=f"LoA=[{r['loa_lower']:.2f},{r['loa_upper']:.2f}]")
                ax.axhline(r["loa_upper"], color="gray", linestyle="--", lw=1)
            ax.set_title(exp, fontsize=10)
            ax.set_xlabel("Mean of true and predicted"); ax.set_ylabel("Predicted - true")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6)
        fig.suptitle(f"Bland-Altman: predicted vs true {label}", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"reg_bland_altman_{mname}.png", dpi=130)
        plt.close(fig)

    # Soft vs binary area
    soft_rows = []
    for exp in GROUPS:
        recs = group_records(exp)
        groups = group_labels(recs, exp == POOLED)
        boot = new_boot(groups)
        sf = np.array([r["soft_areas"]["soft_area_final"] for r in recs], dtype=float)
        so = np.array([r["soft_areas"]["soft_area_oc_tta"] for r in recs], dtype=float)
        bn = np.array([r["soft_areas"]["binary_area"] for r in recs], dtype=float)
        diff = sf - bn
        absdiff = np.abs(diff)
        ratio = np.where(bn > 0, sf / np.maximum(bn, 1e-9), np.nan)
        row = {"experiment": exp, "n": len(recs)}
        for key, vals in [("soft_area_final", sf), ("soft_area_oc_tta", so), ("binary_area", bn),
                          ("soft_minus_binary", diff), ("abs_soft_minus_binary", absdiff), ("ratio_soft_to_binary", ratio)]:
            m, lo, hi = mean_ci_boot(vals, boot)
            row[f"{key}_mean"] = safe(m); row[f"{key}_ci_low"] = safe(lo); row[f"{key}_ci_high"] = safe(hi)
        ok = np.isfinite(ratio)
        row["pearson_r_soft_binary"] = float(pearsonr(sf, bn)[0]) if len(sf) > 2 else None
        row["spearman_rho_soft_binary"] = float(spearmanr(sf, bn)[0]) if len(sf) > 2 else None
        row["mean_ratio_soft_to_binary"] = float(np.nanmean(ratio)) if ok.any() else None
        soft_rows.append(row)
    write_csv("soft_vs_binary_area.csv", soft_rows)

    slook = {r["experiment"]: r for r in soft_rows}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    xpos = np.arange(len(GROUPS)); wbar = 0.27
    for i, (key, label, color) in enumerate([("soft_area_final_mean", "Soft area (final prob sum)", "tab:orange"),
                                             ("soft_area_oc_tta_mean", "Soft area (OC prob sum, pre-OCxOD)", "tab:green"),
                                             ("binary_area_mean", "Binary OC area", "tab:blue")]):
        vals = [slook[e][key] or 0 for e in GROUPS]
        axes[0].bar(xpos + (i - 1) * wbar, vals, wbar, label=label, color=color)
    axes[0].set_xticks(xpos, GROUPS, rotation=25, ha="right")
    axes[0].set_ylabel("Area (pixels)"); axes[0].set_title("Mean soft vs binary cup area")
    axes[0].legend(fontsize=7); axes[0].grid(axis="y", alpha=0.3)
    cmap = plt.get_cmap("tab10")
    for i, exp in enumerate(GROUPS):
        recs = group_records(exp)
        bn = np.array([r["soft_areas"]["binary_area"] for r in recs], dtype=float)
        sf = np.array([r["soft_areas"]["soft_area_final"] for r in recs], dtype=float)
        axes[1].scatter(bn, sf, s=8, alpha=0.5, color=cmap(i % 10), label=exp)
    lim = [0, max(max(r["soft_areas"]["binary_area"], r["soft_areas"]["soft_area_final"]) for r in records) * 1.05]
    axes[1].plot(lim, lim, "k--", lw=1)
    axes[1].set_xlabel("Binary OC area"); axes[1].set_ylabel("Soft final-probability area")
    axes[1].set_title("Soft vs binary area"); axes[1].legend(fontsize=6); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "soft_vs_binary_area.png", dpi=140)
    plt.close(fig)

    # ---------------- 4. Ideal corrections ----------------
    corr_rows = []
    for exp in GROUPS:
        recs = group_records(exp)
        groups = group_labels(recs, exp == POOLED)
        boot = new_boot(groups)
        for var in VARIANTS:
            row = {"experiment": exp, "variant": var, "n": len(recs)}
            for metric in ("dice", "assd", "hd95", "centroid_offset_px", "abs_rel_area_error"):
                vals = [r["variants"][var][metric] for r in recs]
                m, lo, hi = mean_ci_boot(vals, boot)
                row[f"{metric}_mean"] = safe(m)
                row[f"{metric}_ci_low"] = safe(lo)
                row[f"{metric}_ci_high"] = safe(hi)
            corr_rows.append(row)
    write_csv("ideal_correction_metrics.csv", corr_rows)

    decomp_rows = []
    for exp in GROUPS:
        recs = group_records(exp)
        groups = group_labels(recs, exp == POOLED)
        boot = new_boot(groups)
        row = {"experiment": exp, "n": len(recs)}
        init_cent = [r["variants"]["baseline"]["centroid_offset_px"] for r in recs]
        init_area = [r["variants"]["baseline"]["abs_rel_area_error"] for r in recs]
        m, lo, hi = mean_ci_boot(init_cent, boot)
        row["initial_centroid_offset_mean_px"] = safe(m); row["initial_centroid_offset_ci_low"] = safe(lo); row["initial_centroid_offset_ci_high"] = safe(hi)
        m, lo, hi = mean_ci_boot(init_area, boot)
        row["initial_abs_rel_area_error_mean"] = safe(m); row["initial_abs_rel_area_error_ci_low"] = safe(lo); row["initial_abs_rel_area_error_ci_high"] = safe(hi)
        for metric, higher_better in (("dice", True), ("assd", False), ("hd95", False)):
            base = np.array([r["variants"]["baseline"][metric] for r in recs], dtype=float)
            cent = np.array([r["variants"]["centroid"][metric] for r in recs], dtype=float)
            area = np.array([r["variants"]["area"][metric] for r in recs], dtype=float)
            both = np.array([r["variants"]["both"][metric] for r in recs], dtype=float)
            if higher_better:
                g_cent = cent - base; g_area = area - base; g_both = both - base
                interaction = g_both - g_cent - g_area
                residual = 1.0 - both
                prefix = f"{metric}_gain"
            else:
                g_cent = base - cent; g_area = base - area; g_both = base - both
                interaction = g_both - g_cent - g_area
                residual = both
                prefix = f"{metric}_reduction"
            for name, arr in [("centroid", g_cent), ("area", g_area), ("both", g_both),
                              ("interaction", interaction), ("residual", residual)]:
                m, lo, hi = mean_ci_boot(arr, boot)
                row[f"{prefix}_{name}_mean"] = safe(m)
                row[f"{prefix}_{name}_ci_low"] = safe(lo)
                row[f"{prefix}_{name}_ci_high"] = safe(hi)
            # remaining absolute values after both
            m, lo, hi = mean_ci_boot(both, boot)
            row[f"{metric}_after_both_mean"] = safe(m)
            row[f"{metric}_after_both_ci_low"] = safe(lo)
            row[f"{metric}_after_both_ci_high"] = safe(hi)
        # post-correction geometry errors
        for key in ("centroid_offset_px", "abs_rel_area_error"):
            vals = [r["variants"]["both"][key] for r in recs]
            m, lo, hi = mean_ci_boot(vals, boot)
            row[f"after_both_{key}_mean"] = safe(m)
            row[f"after_both_{key}_ci_low"] = safe(lo)
            row[f"after_both_{key}_ci_high"] = safe(hi)
        decomp_rows.append(row)
    write_csv("ideal_correction_decomposition.csv", decomp_rows)

    # Plot ideal corrections
    clook = {(r["experiment"], r["variant"]): r for r in corr_rows}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, metric, title in zip(axes, ("dice", "assd", "hd95"),
                                 ("Ideal correction: Dice", "Ideal correction: ASSD (px)", "Ideal correction: HD95 (px)")):
        for vi, var in enumerate(VARIANTS):
            vals = [clook[(e, var)][f"{metric}_mean"] or 0 for e in GROUPS]
            ax.bar(np.arange(len(GROUPS)) + (vi - 1.5) * 0.2, vals, 0.2, label=VAR_LABEL[var], color=cols[vi])
        ax.set_xticks(np.arange(len(GROUPS)), GROUPS, rotation=20, ha="right")
        ax.set_title(title, fontsize=10); ax.set_ylabel(metric.upper()); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Idealized centroid / area corrections of predicted OC masks", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "ideal_corrections.png", dpi=140)
    plt.close(fig)

    dlook = {r["experiment"]: r for r in decomp_rows}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, metric, title in zip(axes, ("dice", "assd", "hd95"),
                                 ("Dice improvement decomposition", "ASSD reduction decomposition", "HD95 reduction decomposition")):
        prefix = f"{metric}_gain" if metric == "dice" else f"{metric}_reduction"
        for i, (name, label) in enumerate([("centroid", "Translation (centroid)"), ("area", "Scale (area)"), ("both", "Both"), ("residual", "Residual shape")]):
            vals = [dlook[e][f"{prefix}_{name}_mean"] for e in GROUPS]
            vals = [v if v is not None else 0 for v in vals]
            ax.bar(np.arange(len(GROUPS)) + (i - 1.5) * 0.2, vals, 0.2, label=label, color=cols[i])
        ax.set_xticks(np.arange(len(GROUPS)), GROUPS, rotation=20, ha="right")
        ax.set_title(title, fontsize=10); ax.axhline(0, color="gray", lw=0.8); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Decomposition of ideal-correction gains (residual shape: Dice 1-Dice/both; errors: after-both error)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "ideal_correction_decomposition.png", dpi=140)
    plt.close(fig)

    # ---------------- Private per-image detail ----------------
    flat_rows = []
    for r in records:
        flat = {
            "anon_id": r["anon_id"], "experiment": r["experiment"], "image": r["image"],
            "group_id": r["group_id"], "oc_valid": r["oc_valid"], "od_valid": r["od_valid"],
            "quartile_exp": r["quartile_exp"], "quartile_pooled": r["quartile_pooled"],
            "gt_cup_area": r["gt_cup_area"], "gt_od_area": r["gt_od_area"],
            "gt_oc_height": r["gt_oc_height"], "gt_od_height": r["gt_od_height"],
            "gt_cdr_vertical": r["gt_cdr_vertical"], "gt_cdr_area": r["gt_cdr_area"],
        }
        for cfg in CONFIGS:
            for k, v in r["configs"][cfg].items():
                flat[f"cfg_{cfg}_{k}"] = v
        for k, v in r["true_measures"].items():
            flat[k] = v
        for k, v in r["pred_measures"].items():
            flat[k] = v
        for k, v in r["soft_areas"].items():
            flat[k] = v
        for var in VARIANTS:
            for k, v in r["variants"][var].items():
                flat[f"var_{var}_{k}"] = v
        flat_rows.append(flat)
    with (PRIVATE / "per_image_mechanism.csv").open("w", newline="", encoding="utf-8") as f:
        pk = []
        for row in flat_rows:
            for k in row:
                if k not in pk:
                    pk.append(k)
        w = csv.DictWriter(f, fieldnames=pk)
        w.writeheader()
        for row in flat_rows:
            w.writerow({k: row.get(k) for k in pk})
    print("analysis_v3 aggregate CSVs and plots written to", OUT, flush=True)


if __name__ == "__main__":
    main()
