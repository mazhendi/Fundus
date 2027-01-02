"""Extended optic-cup segmentation error analysis (validation sets only).

Uses the five source-dataset single-library models (rim, origa, refuge,
g1020, chaksu), only their validation manifests and only samples where
OC ground truth is valid (audit.csv oc_valid=1). Inference keeps the
original 3-pass TTA and OC<=OD probability constraint. Test sets are not used.

Outputs (analysis_v2/):
  cup_size_quartiles.csv
  perturbation_sensitivity.csv
  partial_correlations.csv
  regional_boundary_errors.csv
  cup_size_quartiles.png, perturbation_sensitivity.png,
  partial_correlations.png, regional_boundary_errors.png
  cup_error_summary.md
Per-image detail (contains relative image names) goes to private/ and is
git-ignored.
"""
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    center_of_mass,
    distance_transform_edt,
)
from scipy.stats import pearsonr, spearmanr, t as t_dist
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PRIVATE = OUT / "private"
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
SCALES = [1, 2, 4, 6, 8]
DIRS = [("up", -1, 0), ("down", 1, 0), ("left", 0, -1), ("right", 0, 1)]
REGIONS = ["up", "down", "left", "right"]

sys.path.insert(0, str(ROOT))
from evaluate import on_grid, predict  # noqa: E402
from fundus_data import ROI  # noqa: E402
from metrics import boundary, measure  # noqa: E402
from model import Baseline  # noqa: E402


def load_validity():
    out = {}
    with (DATA / "audit.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            p = DATA / f"{r['dataset']}/ROIs/image/{r['id']}.png"
            out[p] = (bool(int(r["oc_valid"])), bool(int(r["od_valid"])))
    return out


def boundary_contrast(gray, mask):
    if not mask.any():
        return None
    inner = mask & ~binary_erosion(mask, iterations=2)
    outer = binary_dilation(mask, iterations=2) & ~mask
    if not inner.any() or not outer.any():
        return None
    return float(abs(gray[inner].mean() - gray[outer].mean()))


def shift_mask(mask, dy, dx):
    h, w = mask.shape
    out = np.zeros_like(mask)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = mask[sy0:sy1, sx0:sx1]
    return out


def dice_bool(a, b):
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 1.0
    return 2.0 * int((a & b).sum()) / denom


def partial_corr(x, y, z):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(x)
    if n < 4:
        return float("nan")
    A = np.column_stack([np.ones(n), z])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.clip(np.corrcoef(rx, ry)[0, 1], -1.0, 1.0))


def partial_stats(records, ykey, zkey="cup_height", B=5000):
    xs, ys, zs = [], [], []
    for r in records:
        x, y, z = r.get("oc_boundary_contrast"), r.get(ykey), r.get(zkey)
        if x is None or y is None or z is None:
            continue
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
            continue
        xs.append(float(x)); ys.append(float(y)); zs.append(float(z))
    n = len(xs)
    row = dict(metric=ykey, control=zkey, n=n, partial_r=None, ci_low=None, ci_high=None,
               p_value=None, bootstrap_B=B, raw_pearson_r=None, spearman_rho=None, spearman_p=None)
    if n < 4:
        return row
    x = np.array(xs); y = np.array(ys); z = np.array(zs)
    r = partial_corr(x, y, z)
    row["partial_r"] = r if np.isfinite(r) else None
    if np.isfinite(r):
        df = n - 3
        if abs(r) < 1:
            tv = r * math.sqrt(df / (1 - r * r))
            row["p_value"] = float(2 * t_dist.sf(abs(tv), df))
        else:
            row["p_value"] = 0.0
        rng = np.random.default_rng(20261218)
        boots = []
        for _ in range(B):
            idx = rng.integers(0, n, n)
            rb = partial_corr(x[idx], y[idx], z[idx])
            if np.isfinite(rb):
                boots.append(rb)
        if boots:
            row["ci_low"] = float(np.percentile(boots, 2.5))
            row["ci_high"] = float(np.percentile(boots, 97.5))
    if np.std(x) > 0 and np.std(y) > 0:
        row["raw_pearson_r"] = float(pearsonr(x, y)[0])
        sr = spearmanr(x, y)
        row["spearman_rho"] = float(sr[0])
        row["spearman_p"] = float(sr[1])
    return row


def stat(records, key, kind="mean"):
    vals = [float(r[key]) for r in records if r.get(key) is not None and np.isfinite(r[key])]
    if not vals:
        return None
    if kind == "mean":
        return float(np.mean(vals))
    if kind == "std":
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    if kind == "median":
        return float(np.median(vals))
    raise ValueError(kind)


def quartile_rows(exp, records):
    ordered = sorted(records, key=lambda r: (r["cup_height"], r["image"]))
    chunks = np.array_split(np.arange(len(ordered)), 4) if len(ordered) >= 4 else []
    groups = [("ALL", records)] + [
        (f"Q{i + 1}", [ordered[j] for j in idx]) for i, idx in enumerate(chunks)
    ]
    rows = []
    for label, recs in groups:
        if not recs:
            continue
        rows.append({
            "experiment": exp,
            "quartile": label,
            "n": len(recs),
            "cup_height_min": float(min(r["cup_height"] for r in recs)),
            "cup_height_max": float(max(r["cup_height"] for r in recs)),
            "cup_height_mean": stat(recs, "cup_height"),
            "cup_area_mean": stat(recs, "gt_cup_area"),
            "dice_mean": stat(recs, "oc_dice"),
            "dice_std": stat(recs, "oc_dice", "std"),
            "hd95_mean": stat(recs, "oc_hd95"),
            "hd95_median": stat(recs, "oc_hd95", "median"),
            "assd_mean": stat(recs, "oc_assd"),
            "assd_median": stat(recs, "oc_assd", "median"),
            "abs_area_error_px_mean": stat(recs, "abs_area_error_px"),
            "abs_area_error_px_median": stat(recs, "abs_area_error_px", "median"),
            "rel_area_error_signed_mean": stat(recs, "rel_area_error"),
            "abs_rel_area_error_mean": stat(recs, "abs_rel_area_error"),
            "centroid_offset_px_mean": stat(recs, "centroid_offset_px"),
            "centroid_offset_px_median": stat(recs, "centroid_offset_px", "median"),
            "centroid_offset_n": sum(r.get("centroid_offset_px") is not None for r in recs),
            "vcdr_mae_mean": stat(recs, "vcdr_mae"),
            "vcdr_valid_n": sum(r.get("vcdr_mae") is not None for r in recs),
            "assd_norm_od_mean": stat(recs, "oc_assd_norm_od"),
            "assd_norm_od_median": stat(recs, "oc_assd_norm_od", "median"),
            "assd_norm_od_n": sum(r.get("oc_assd_norm_od") is not None for r in recs),
            "hd95_norm_od_mean": stat(recs, "oc_hd95_norm_od"),
            "hd95_norm_od_n": sum(r.get("oc_hd95_norm_od") is not None for r in recs),
        })
    return rows


def summarize_perturbations(all_pert):
    rows = []
    for exp, d in all_pert.items():
        for (op, scale, direction), vals in d.items():
            arr = np.array(vals, dtype=float)
            if not len(arr):
                continue
            rows.append({
                "experiment": exp, "operation": op, "scale_px": scale,
                "direction": direction, "n": len(arr),
                "dice_mean": float(arr.mean()),
                "dice_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "dice_median": float(np.median(arr)),
                "dice_min": float(arr.min()),
                "dice_max": float(arr.max()),
            })
    rows.sort(key=lambda r: (r["experiment"], r["operation"], r["direction"], r["scale_px"]))
    return rows


def regional_agg(exp, per_region, pixel_vals, n_samples, n_excluded):
    # per_region: region -> list of dict(mean_abs, mean_signed, n)
    # pixel_vals: region -> list of signed error arrays (concatenated)
    rows = []
    concat = {r: (np.concatenate(pixel_vals[r]) if pixel_vals.get(r) else np.array([])) for r in REGIONS}
    total_abs_mass = sum(float(np.abs(concat[r]).sum()) for r in REGIONS)
    for region in REGIONS:
        pv = concat[region]
        samples = per_region.get(region, [])
        if len(pv):
            absv = np.abs(pv)
            rows.append({
                "experiment": exp,
                "region": region,
                "n_samples": n_samples,
                "n_excluded_empty_or_invalid": n_excluded,
                "n_boundary_pixels": int(len(pv)),
                "abs_err_mean_px": float(absv.mean()),
                "abs_err_std_px": float(absv.std(ddof=1)) if len(pv) > 1 else 0.0,
                "abs_err_median_px": float(np.median(absv)),
                "abs_err_p95_px": float(np.percentile(absv, 95)),
                "signed_offset_mean_px": float(pv.mean()),
                "signed_offset_std_px": float(pv.std(ddof=1)) if len(pv) > 1 else 0.0,
                "signed_offset_median_px": float(np.median(pv)),
                "outside_rate_positive": float((pv > 0).mean()),
                "inside_rate_negative": float((pv < 0).mean()),
                "abs_error_mass_fraction": float(absv.sum() / total_abs_mass) if total_abs_mass > 0 else None,
                "sample_abs_err_mean_px": float(np.mean([s["mean_abs"] for s in samples])) if samples else None,
                "sample_signed_offset_mean_px": float(np.mean([s["mean_signed"] for s in samples])) if samples else None,
            })
        else:
            rows.append({
                "experiment": exp, "region": region, "n_samples": n_samples,
                "n_excluded_empty_or_invalid": n_excluded, "n_boundary_pixels": 0,
                "abs_err_mean_px": None, "abs_err_std_px": None, "abs_err_median_px": None,
                "abs_err_p95_px": None, "signed_offset_mean_px": None,
                "signed_offset_std_px": None, "signed_offset_median_px": None,
                "outside_rate_positive": None, "inside_rate_negative": None,
                "abs_error_mass_fraction": None, "sample_abs_err_mean_px": None,
                "sample_signed_offset_mean_px": None,
            })
    return rows


def fmt(v, nd=3):
    if v is None:
        return "—"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "—"
        return f"{v:.{nd}f}"
    return str(v)


def main():
    OUT.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validity = load_validity()

    all_records = {}
    all_pert = {}
    region_rows = []
    pooled_pixel_vals = {r: [] for r in REGIONS}
    pooled_per_region = {r: [] for r in REGIONS}
    pooled_region_counts = [0, 0]
    sample_counts = {}

    for exp, rel in EXPERIMENTS:
        run_dir = RUNS / rel
        ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        settings = ck["plan"]
        grid = ck.get("eval_size", ck["size"])
        run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        val_paths = run_json["manifest"]["validation"]
        assert val_paths == ck["splits"]["validation"], exp
        rows = [(DATA / p, DATA / p.replace("/ROIs/image/", "/ROIs/mask/")) for p in val_paths]
        assert all(p in validity for p, _ in rows)
        model = Baseline()
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        plan = SimpleNamespace(settings=settings)
        ds = ROI(rows, ck["size"], mask_size=grid, validity=validity)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4)

        records = []
        pert = {}
        for op in ("dilate", "erode"):
            for k in SCALES:
                pert[(op, k, "all")] = []
        for k in SCALES:
            for dn, _, _ in DIRS:
                pert[("translate", k, dn)] = []
            pert[("translate", k, "mean")] = []
        per_region = {r: [] for r in REGIONS}
        pixel_vals = {r: [] for r in REGIONS}
        n_excluded_region = 0
        sample_idx = 0
        with torch.inference_mode():
            for x, y, *flags in loader:
                masks = predict(model, x.to(device), grid, plan)
                xg = on_grid(x, grid).cpu()
                p_all = masks.cpu().numpy()
                t_all = y.bool().numpy()
                v_all = flags[0].tolist() if flags else [[True, True]] * len(x)
                for b in range(len(x)):
                    rel_path = val_paths[sample_idx]
                    sample_idx += 1
                    valid = v_all[b]
                    if not valid[0]:
                        continue
                    p = p_all[b]
                    t = t_all[b]
                    rec = dict(image=rel_path, **measure(p, t, valid))
                    arr = xg[b].numpy().transpose(1, 2, 0)
                    gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2] + 1) / 2
                    gt = t[0]
                    pr = p[0]
                    gt_area = int(gt.sum())
                    pr_area = int(pr.sum())
                    rec["cup_height"] = rec["gt_oc_height"]
                    rec["gt_cup_area"] = gt_area
                    rec["pred_cup_area"] = pr_area
                    rec["abs_area_error_px"] = abs(pr_area - gt_area)
                    rec["rel_area_error"] = (pr_area - gt_area) / gt_area if gt_area else None
                    rec["abs_rel_area_error"] = abs(pr_area - gt_area) / gt_area if gt_area else None
                    rec["empty_pred_cup"] = int(pr_area == 0)
                    if pr_area > 0 and gt_area > 0:
                        gy, gx = center_of_mass(gt)
                        py, px = center_of_mass(pr)
                        rec["centroid_offset_px"] = float(math.hypot(gy - py, gx - px))
                    else:
                        rec["centroid_offset_px"] = None
                    rec["oc_boundary_contrast"] = boundary_contrast(gray, gt)
                    if valid[1] and rec.get("gt_od_height"):
                        od_d = float(rec["gt_od_height"])
                        rec["gt_od_diameter_px"] = od_d
                        rec["oc_assd_norm_od"] = rec["oc_assd"] / od_d if rec.get("oc_assd") is not None else None
                        rec["oc_hd95_norm_od"] = rec["oc_hd95"] / od_d if rec.get("oc_hd95") is not None else None
                    else:
                        rec["gt_od_diameter_px"] = None
                        rec["oc_assd_norm_od"] = None
                        rec["oc_hd95_norm_od"] = None

                    # ---- natural sensitivity: perturb true OC mask ----
                    d_out = distance_transform_edt(~gt)
                    d_in = distance_transform_edt(gt)
                    for k in SCALES:
                        pert[("dilate", k, "all")].append(dice_bool(d_out <= k, gt))
                        pert[("erode", k, "all")].append(dice_bool(d_in > k, gt))
                        vals = []
                        for dn, ddy, ddx in DIRS:
                            sh = shift_mask(gt, ddy * k, ddx * k)
                            dv = dice_bool(sh, gt)
                            pert[("translate", k, dn)].append(dv)
                            vals.append(dv)
                        pert[("translate", k, "mean")].append(float(np.mean(vals)))

                    # ---- regional boundary error (GT cup boundary vs predicted cup) ----
                    b_gt = boundary(gt)
                    b_pred = boundary(pr)
                    if not b_gt.any() or not b_pred.any():
                        n_excluded_region += 1
                    else:
                        abs_map = distance_transform_edt(~b_pred)
                        ys, xs = np.nonzero(b_gt)
                        abs_err = abs_map[ys, xs]
                        inside = pr[ys, xs]
                        # positive: GT boundary pixel outside predicted cup (under-coverage)
                        # negative: GT boundary pixel inside predicted cup (over-coverage)
                        signed = abs_err * np.where(inside, -1.0, 1.0)
                        cy, cx = center_of_mass(gt)
                        ang = np.degrees(np.arctan2(ys - cy, xs - cx))
                        masks_reg = {
                            "right": (ang >= -45) & (ang < 45),
                            "down": (ang >= 45) & (ang < 135),
                            "left": (ang >= 135) | (ang < -135),
                            "up": (ang >= -135) & (ang < -45),
                        }
                        for reg, m in masks_reg.items():
                            if m.any():
                                per_region[reg].append({
                                    "mean_abs": float(abs_err[m].mean()),
                                    "mean_signed": float(signed[m].mean()),
                                    "n": int(m.sum()),
                                })
                                pixel_vals[reg].append(signed[m])
                    records.append(rec)
        assert sample_idx == len(rows), (sample_idx, len(rows))
        all_records[exp] = records
        all_pert[exp] = pert
        rrows = regional_agg(exp, per_region, pixel_vals, len(records), n_excluded_region)
        region_rows.extend(rrows)
        for reg in REGIONS:
            pooled_pixel_vals[reg].extend(pixel_vals[reg])
            pooled_per_region[reg].extend(per_region[reg])
        pooled_region_counts[0] += len(records)
        pooled_region_counts[1] += n_excluded_region
        sample_counts[exp] = (len(rows), len(records), n_excluded_region)
        print(f"{exp}: validation={len(rows)} oc_valid_used={len(records)} region_excluded={n_excluded_region}", flush=True)

    # Pooled source records
    pooled_records = []
    for exp, _ in EXPERIMENTS:
        for r in all_records[exp]:
            rr = dict(r)
            rr["image"] = exp + "|" + r["image"]
            pooled_records.append(rr)
        for key, vals in all_pert[exp].items():
            if key not in all_pert.get(POOLED, {}):
                all_pert[POOLED] = all_pert.get(POOLED, {})
                all_pert[POOLED][key] = []
            all_pert[POOLED][key].extend(vals)
    pooled_region_rows = regional_agg(POOLED, pooled_per_region, pooled_pixel_vals,
                                      pooled_region_counts[0], pooled_region_counts[1])
    region_rows.extend(pooled_region_rows)
    sample_counts[POOLED] = (sum(sample_counts[e][0] for e, _ in EXPERIMENTS),
                             pooled_region_counts[0], pooled_region_counts[1])

    # ---- CSV: quartiles ----
    qrows = []
    for exp, _ in EXPERIMENTS:
        qrows.extend(quartile_rows(exp, all_records[exp]))
    qrows.extend(quartile_rows(POOLED, pooled_records))
    with (OUT / "cup_size_quartiles.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(qrows[0].keys()))
        w.writeheader(); w.writerows(qrows)

    # ---- CSV: perturbation sensitivity ----
    prows = summarize_perturbations(all_pert)
    with (OUT / "perturbation_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prows[0].keys()))
        w.writeheader(); w.writerows(prows)

    # ---- CSV: partial correlations ----
    crows = []
    for exp in [e for e, _ in EXPERIMENTS] + [POOLED]:
        recs = pooled_records if exp == POOLED else all_records[exp]
        for metric in ("oc_dice", "oc_assd", "oc_hd95"):
            row = partial_stats(recs, metric)
            row["experiment"] = exp
            crows.append(row)
    cfields = ["experiment", "metric", "control", "n", "partial_r", "ci_low", "ci_high",
               "p_value", "bootstrap_B", "raw_pearson_r", "spearman_rho", "spearman_p"]
    with (OUT / "partial_correlations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cfields)
        w.writeheader(); w.writerows(crows)

    # ---- CSV: regional boundary errors ----
    with (OUT / "regional_boundary_errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(region_rows[0].keys()))
        w.writeheader(); w.writerows(region_rows)

    # ---- private per-image detail ----
    private = []
    for exp, _ in EXPERIMENTS:
        for r in all_records[exp]:
            rr = dict(r); rr["experiment"] = exp; private.append(rr)
    pkeys = []
    for r in private:
        for k in r:
            if k not in pkeys:
                pkeys.append(k)
    with (PRIVATE / "per_image_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pkeys)
        w.writeheader(); w.writerows(private)

    # ---- Plots ----
    labels = [e for e, _ in EXPERIMENTS] + [POOLED]
    # 1) quartile grouped bars
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    panels = [
        ("dice_mean", "OC Dice", "Cup height quartile vs OC Dice"),
        ("hd95_mean", "OC HD95 (px)", "Cup height quartile vs OC HD95"),
        ("assd_norm_od_mean", "OC ASSD / GT OD diameter", "Cup height quartile vs normalized boundary error"),
        ("centroid_offset_px_mean", "Centroid offset (px)", "Cup height quartile vs centroid offset"),
    ]
    qlookup = {(r["experiment"], r["quartile"]): r for r in qrows}
    xpos = np.arange(len(labels))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    wbar = 0.2
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        for qi, q in enumerate(["Q1", "Q2", "Q3", "Q4"]):
            vals = [qlookup[(e, q)][key] if qlookup[(e, q)][key] is not None else np.nan for e in labels]
            ax.bar(xpos + (qi - 1.5) * wbar, vals, wbar, label=q, color=colors[qi])
        ax.set_xticks(xpos, labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(OUT / "cup_size_quartiles.png", dpi=140)
    plt.close(fig)

    # 2) perturbation sensitivity curves
    plook = {(r["experiment"], r["operation"], r["direction"], r["scale_px"]): r for r in prows}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, exp in zip(axes.flat, labels):
        for op, direction, color, marker in [
            ("translate", "mean", "tab:blue", "o"),
            ("dilate", "all", "tab:red", "s"),
            ("erode", "all", "tab:green", "^"),
        ]:
            ys = [plook.get((exp, op, direction, k), {}).get("dice_mean", np.nan) for k in SCALES]
            ax.plot(SCALES, ys, marker=marker, color=color, label=op if direction in ("all", "mean") else op)
        ax.set_title(exp, fontsize=10)
        ax.set_xlabel("perturbation scale k (px)"); ax.set_ylabel("Dice vs. original GT cup")
        ax.set_xticks(SCALES); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Natural sensitivity of OC Dice to GT cup mask perturbation", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "perturbation_sensitivity.png", dpi=140)
    plt.close(fig)

    # 3) partial correlations with bootstrap CI
    clook = {(r["experiment"], r["metric"]): r for r in crows}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, metric, title in zip(axes, ("oc_dice", "oc_assd", "oc_hd95"),
                                 ("Partial r: contrast vs OC Dice", "Partial r: contrast vs OC ASSD", "Partial r: contrast vs OC HD95")):
        ys = []
        for e in labels:
            r = clook.get((e, metric), {})
            ys.append(r.get("partial_r") if r.get("partial_r") is not None else np.nan)
        lo = [clook.get((e, metric), {}).get("ci_low") if clook.get((e, metric), {}).get("ci_low") is not None else np.nan for e in labels]
        hi = [clook.get((e, metric), {}).get("ci_high") if clook.get((e, metric), {}).get("ci_high") is not None else np.nan for e in labels]
        y = np.array(ys, dtype=float)
        err_lo = y - np.array(lo, dtype=float)
        err_hi = np.array(hi, dtype=float) - y
        ax.bar(np.arange(len(labels)), y, color="tab:purple", alpha=0.75)
        ax.errorbar(np.arange(len(labels)), y, yerr=[err_lo, err_hi], fmt="none", ecolor="black", capsize=3)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
        ax.set_ylim(-1.05, 1.05); ax.set_ylabel("Partial correlation (95% bootstrap CI)")
        ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Partial correlation of OC boundary contrast with error metrics controlling cup height", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "partial_correlations.png", dpi=140)
    plt.close(fig)

    # 4) regional boundary error plots
    rlook = {(r["experiment"], r["region"]): r for r in region_rows}
    fig, axes = plt.subplots(2, 6, figsize=(22, 7))
    for ci, exp in enumerate(labels):
        for ri, (key, title, ylab) in enumerate([
            ("abs_err_mean_px", "Mean absolute error (px)", "mean |error| (px)"),
            ("signed_offset_mean_px", "Mean signed offset (px, +outside)", "mean signed offset (px)"),
        ]):
            ax = axes[ri, ci]
            vals = [rlook.get((exp, reg), {}).get(key) for reg in REGIONS]
            cols = ["tab:orange" if (v is not None and v > 0) else "tab:blue" for v in vals]
            ax.bar(range(4), [0 if v is None else v for v in vals], color=cols)
            ax.set_xticks(range(4), ["Up", "Down", "Left", "Right"])
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_title(f"{exp}\n{title}", fontsize=8)
            if ci == 0:
                ax.set_ylabel(ylab, fontsize=8)
            ax.grid(axis="y", alpha=0.3)
    fig.suptitle("OC boundary error by region (GT cup boundary pixels; + = GT boundary outside prediction)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "regional_boundary_errors.png", dpi=140)
    plt.close(fig)

    # ---- Markdown summary ----
    md = ["# 视杯分割误差深入分析（五个源数据集单库验证集）", "",
          "仅使用 `rim/origa/refuge/g1020/chaksu` 各自单库模型的验证集；严格遵守 `audit.csv` 的 `oc_valid` 有效性规则（g1020 的 disc-only 样本不进入 OC 分析）。未访问测试集。", "",
          "## 样本与排除", "",
          "| 实验 | 验证集总数 | OC 有效分析样本 | 区域边界分析排除（预测杯为空） |",
          "|---|---:|---:|---:|"]
    for exp in labels:
        a, b, c = sample_counts[exp]
        md.append(f"| {exp} | {a} | {b} | {c} |")
    md += ["", "## 定义", "",
           "- `abs_area_error_px = |pred_area - gt_area|`；`rel_area_error_signed = (pred_area - gt_area)/gt_area`；表中还给出 `|rel|`",
           "- `centroid_offset_px`：预测杯与真实杯质心的欧氏距离（预测杯为空时为空）",
           "- 归一化边界误差：`OC ASSD / GT OD diameter`（真实视盘直径取与 vCDR 一致的垂直包围盒高度 `gt_od_height`），同时记录 HD95 归一化值；仅在 OD 标注有效时计算",
           "- 边界对比度：GT 视杯边界内外各 2 像素环带内 RGB 灰度均值的绝对差",
           "- 掩膜扰动：膨胀/腐蚀为欧氏圆盘半径 k 像素；平移为上下左右四个方向各 k 像素，主表取四方向均值",
           "- 偏相关：控制 `cup_height` 后边界对比度与指标的 Pearson 偏相关；95% CI 为 5000 次 percentile Bootstrap",
           "- 区域：以 GT 视杯质心为原点按角度划分上/下/左/右四个 90° 象限；对每个 GT 杯边界像素计算到预测杯边界的最短距离（绝对误差），符号定义为正=GT 边界落在预测杯外（预测不足/欠覆盖），负=落在预测杯内（预测外扩/过覆盖）", "",
           "## 1. 视杯高度四分位分组", "",
           "| 实验 | 分组 | n | 杯高范围(px) | Dice | HD95 | ASSD | 绝对面积误差(px) | 相对面积误差均值(有符号) | 绝对相对面积误差 | 质心偏移(px) | vCDR MAE | ASSD/OD直径 |",
           "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in qrows:
        md.append(
            f"| {r['experiment']} | {r['quartile']} | {r['n']} | {fmt(r['cup_height_min'], 1)}–{fmt(r['cup_height_max'], 1)} | "
            f"{fmt(r['dice_mean'])} | {fmt(r['hd95_mean'], 2)} | {fmt(r['assd_mean'], 2)} | "
            f"{fmt(r['abs_area_error_px_mean'], 1)} | {fmt(r['rel_area_error_signed_mean'], 4)} | "
            f"{fmt(r['abs_rel_area_error_mean'], 4)} | {fmt(r['centroid_offset_px_mean'], 2)} | "
            f"{fmt(r['vcdr_mae_mean'], 4)} | {fmt(r['assd_norm_od_mean'], 4)} |"
        )
    md += ["", "## 2. 真实视杯掩膜扰动下的自然 Dice 敏感度", "",
           "| 实验 | 操作 | k=1 | k=2 | k=4 | k=6 | k=8 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for exp in labels:
        for op, direction, name in [("translate", "mean", "translate (mean 4 dirs)"),
                                    ("dilate", "all", "dilate"), ("erode", "all", "erode")]:
            vals = [plook.get((exp, op, direction, k), {}).get("dice_mean") for k in SCALES]
            md.append(f"| {exp} | {name} | " + " | ".join(fmt(v, 4) for v in vals) + " |")
    md += ["", "各方向平移与标准差见 `perturbation_sensitivity.csv`。", "",
           "## 3. 控制视杯大小后的偏相关（边界对比度 vs 指标，Bootstrap 95% CI）", "",
           "| 实验 | 指标 | n | 偏相关 r | 95% CI | p 值(近似) | 原始 Pearson r | Spearman rho |",
           "|---|---|---:|---:|---|---:|---:|---:|"]
    for r in crows:
        md.append(
            f"| {r['experiment']} | {r['metric']} | {r['n']} | {fmt(r['partial_r'], 3)} | "
            f"[{fmt(r['ci_low'], 3)}, {fmt(r['ci_high'], 3)}] | {fmt(r['p_value'], 4)} | "
            f"{fmt(r['raw_pearson_r'], 3)} | {fmt(r['spearman_rho'], 3)} |"
        )
    md += ["", "## 4. 视杯边界四区域误差（GT 边界像素视角）", "",
           "| 实验 | 区域 | 边界像素数 | 平均绝对误差(px) | P95绝对误差(px) | 平均有符号偏移(px) | 正偏移比例(GT在外) | 误差量占比 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in region_rows:
        md.append(
            f"| {r['experiment']} | {r['region']} | {r['n_boundary_pixels']} | {fmt(r['abs_err_mean_px'], 3)} | "
            f"{fmt(r['abs_err_p95_px'], 2)} | {fmt(r['signed_offset_mean_px'], 3)} | "
            f"{fmt(r['outside_rate_positive'], 3)} | {fmt(r['abs_error_mass_fraction'], 3)} |"
        )
    md += ["", "统计图：`cup_size_quartiles.png`、`perturbation_sensitivity.png`、`partial_correlations.png`、`regional_boundary_errors.png`。",
           "逐图明细（含图像相对路径，仅本地）保存在 `private/per_image_metrics.csv`，不提交 GitHub。"]
    (OUT / "cup_error_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Wrote cup error analysis CSVs, plots, and cup_error_summary.md to", OUT, flush=True)


if __name__ == "__main__":
    main()
