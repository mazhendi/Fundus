"""Build aggregate Markdown report and overlap heatmap from analysis_v2 CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(s, nd=3, pct=False):
    if s in ("", None):
        return "—"
    try:
        v = float(s)
    except ValueError:
        return s
    if pct:
        return f"{v * 100:.1f}%"
    return f"{v:.{nd}f}"


overlap = read("overlap_matrix.csv")
internal = read("split_internal_overlap.csv")
quart = read("cup_size_quartiles.csv")
pert = read("perturbation_sensitivity.csv")
partial = read("partial_correlations.csv")
region = read("regional_boundary_errors.csv")

# Heatmap of ROI-hash overlap fraction of single set
exps = ["rim", "drishti", "origa", "refuge", "g1020", "chaksu"]
splits = ["train", "validation", "test"]
mat = np.zeros((len(exps) * 3, 2))
labels = []
lookup = {(r["single_experiment"], r["single_split"]): r for r in overlap}
for i, e in enumerate(exps):
    for j, sp in enumerate(splits):
        r = lookup[(e, sp)]
        mat[i * 3 + j, 0] = float(r["zero_train_roi_hash_frac_of_single"])
        mat[i * 3 + j, 1] = float(r["zero_validation_roi_hash_frac_of_single"])
        labels.append(f"{e}-{sp}")
fig, ax = plt.subplots(figsize=(5.2, 8))
im = ax.imshow(mat, cmap="Reds", vmin=0, vmax=1, aspect="auto")
ax.set_xticks([0, 1], ["zero_train", "zero_validation"])
ax.set_yticks(range(len(labels)), labels, fontsize=8)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if mat[i, j] > 0.6 else "black")
ax.set_title("ROI-hash overlap fraction\n(single split -> zero split)")
fig.colorbar(im, ax=ax, fraction=0.05)
fig.tight_layout()
fig.savefig(OUT / "overlap_heatmap.png", dpi=140)
plt.close(fig)

lines = ["# Fundus Plan B 实验数据重叠核查与视杯误差深入分析（analysis_v2）", "",
         "分析对象：六个单库监督实验（rim/drishti/origa/refuge/g1020/chaksu）与五源联合零样本 Drishti 留出实验（zero_drishti）。全部仅使用 `research/od-oc-dg` 现有模型与验证集推理；未训练新模型、未修改模型架构、未访问测试集标签。", "",
         "## 1. 数据划分重叠核查（overlap_matrix.csv）", "",
         "- 七组实验各自内部 train / validation / test 之间按文件路径、原图 SHA-256、ROI 像素 SHA-256 三种口径的重叠全部为 **0**（见 `split_internal_overlap.csv`）。",
         "- 五源联合（zero_drishti）的 train/validation 与单库实验划分存在系统性对应关系：", ""]
lines.append("| 单库实验 | 拆分 | n | 与 zero_train 重叠(path/sha256/ROI) | 与 zero_val 重叠(path/sha256/ROI) |")
lines.append("|---|---|---:|---:|---:|")
for e in exps:
    for sp in splits:
        r = lookup[(e, sp)]
        lines.append(
            f"| {e} | {sp} | {r['single_n']} | {r['zero_train_path_overlap']}/{r['zero_train_sha256_overlap']}/{r['zero_train_roi_hash_overlap']} | "
            f"{r['zero_validation_path_overlap']}/{r['zero_validation_sha256_overlap']}/{r['zero_validation_roi_hash_overlap']} |"
        )
lines += ["",
          "要点：",
          "- 对 rim、origa、refuge、g1020：单库 train 与 validation 的全部图像均出现在五源联合训练集 zero_train 中；单库 test 全部等于（或几乎等于）联合验证集 zero_val。",
          "- 对 Chaksu：单库 train+validation 按路径全部在 zero_train 中（哈希口径有 4 条以内差异，源于重复图像分组边界）；单库 test 203 张中 202 张在 zero_val、1 张落入 zero_train，对应 zero_val 少 1 条的状态。",
          "- 对 Drishti：单库 train/validation/test 与 zero_train、zero_val 重叠均为 0（Drishti-GS 整库被留作零样本目标域）。",
          "- 因此 zero_drishti 的 validation 实际等同于五个源数据集的池化测试集，而单库验证集实际包含在 zero_train 中；解读单库验证结果与零样本验证结果时应考虑这一划分关系。",
          "- `overlap_pairwise_roi_hash.csv` 给出全部集合两两之间的 ROI 哈希重叠计数矩阵；`overlap_heatmap.png` 为可视化。", "",
          "## 2. 视杯分割误差深入分析（五个源数据集单库验证集，共 655 张，OC 有效 620 张）", "",
          "详细结果、定义与全部表格见 `cup_error_summary.md` 及对应 CSV；以下为要点汇总。", "",
          "### 2.1 视杯高度四分位分组（pooled_source）", "",
          "| 分组 | n | 杯高范围(px) | OC Dice | HD95 | ASSD | 绝对面积误差(px) | 相对面积误差(有符号) | 绝对相对面积误差 | 质心偏移(px) | vCDR MAE | ASSD/OD直径 |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in quart:
    if r["experiment"] == "pooled_source":
        lines.append(
            f"| {r['quartile']} | {r['n']} | {fnum(r['cup_height_min'], 1)}–{fnum(r['cup_height_max'], 1)} | "
            f"{fnum(r['dice_mean'])} | {fnum(r['hd95_mean'], 2)} | {fnum(r['assd_mean'], 2)} | "
            f"{fnum(r['abs_area_error_px_mean'], 1)} | {fnum(r['rel_area_error_signed_mean'], 4)} | "
            f"{fnum(r['abs_rel_area_error_mean'], 4)} | {fnum(r['centroid_offset_px_mean'], 2)} | "
            f"{fnum(r['vcdr_mae_mean'], 4)} | {fnum(r['assd_norm_od_mean'], 4)} |"
        )
lines += ["", "### 2.2 掩膜扰动自然敏感性（pooled_source，Dice 均值）", "",
          "| 操作 | k=1 | k=2 | k=4 | k=6 | k=8 |", "|---|---:|---:|---:|---:|---:|"]
pl = {(r["experiment"], r["operation"], r["direction"], r["scale_px"]): r for r in pert}
for op, direction, name in [("translate", "mean", "平移（四方向平均）"), ("dilate", "all", "膨胀"), ("erode", "all", "腐蚀")]:
    vals = [fnum(pl[("pooled_source", op, direction, str(k))]["dice_mean"], 4) for k in (1, 2, 4, 6, 8)]
    lines.append(f"| {name} | " + " | ".join(vals) + " |")
lines += ["", "### 2.3 控制视杯高度后的偏相关（边界对比度 vs 指标，Bootstrap 95% CI）", "",
          "| 实验 | OC Dice r [95% CI] | OC ASSD r [95% CI] | OC HD95 r [95% CI] |", "|---|---|---|---|"]
cl = {(r["experiment"], r["metric"]): r for r in partial}
for e in ["rim", "origa", "refuge", "g1020", "chaksu", "pooled_source"]:
    cells = []
    for m in ("oc_dice", "oc_assd", "oc_hd95"):
        r = cl[(e, m)]
        cells.append(f"{fnum(r['partial_r'], 3)} [{fnum(r['ci_low'], 3)}, {fnum(r['ci_high'], 3)}]")
    lines.append(f"| {e} | " + " | ".join(cells) + " |")
lines += ["", "### 2.4 视杯边界四区域误差要点（pooled_source，像素级）", "",
          "| 区域 | 边界像素数 | 绝对误差均值(px) | P95(px) | 有符号偏移均值(px) | 正偏移比例(GT在外) | 误差量占比 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
for r in region:
    if r["experiment"] == "pooled_source":
        lines.append(f"| {r['region']} | {r['n_boundary_pixels']} | {fnum(r['abs_err_mean_px'], 3)} | {fnum(r['abs_err_p95_px'], 2)} | {fnum(r['signed_offset_mean_px'], 3)} | {fnum(r['outside_rate_positive'], 3)} | {fnum(r['abs_error_mass_fraction'], 3)} |")
lines += ["",
          "各实验分区域结果见 `regional_boundary_errors.csv`；逐图明细仅保存在本地 `private/`，不提交 GitHub。", "",
          "## 3. 输出文件",
          "- 脚本：`analysis_v2/overlap_analysis.py`、`analysis_v2/cup_error_analysis.py`、`analysis_v2/build_report.py`",
          "- 汇总 CSV：`overlap_matrix.csv`、`split_internal_overlap.csv`、`overlap_pairwise_roi_hash.csv`、`cup_size_quartiles.csv`、`perturbation_sensitivity.csv`、`partial_correlations.csv`、`regional_boundary_errors.csv`",
          "- Markdown：`summary.md`（本文件）、`cup_error_summary.md`",
          "- 统计图：`overlap_heatmap.png`、`cup_size_quartiles.png`、`perturbation_sensitivity.png`、`partial_correlations.png`、`regional_boundary_errors.png`",
          "- 未上传：任何眼底图像、模型权重、逐图身份信息或患者信息；`private/` 已被 `.gitignore` 排除。"]
(OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote summary.md and overlap_heatmap.png")
