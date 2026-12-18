"""Build analysis_v3/summary.md from the aggregate CSVs (no per-image identities)."""
import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def f3(s, nd=4):
    if s in ("", None):
        return "—"
    try:
        v = float(s)
    except ValueError:
        return s
    return f"{v:.{nd}f}"


EXPS = ["rim", "origa", "refuge", "g1020", "chaksu", "pooled_source"]
CFG_LABEL = {"no_tta": "无TTA", "tta_only": "仅TTA", "ocxod_only": "仅OC×OD", "tta_ocxod": "TTA+OC×OD"}
VAR_LABEL = {"baseline": "原始预测", "centroid": "质心对齐", "area": "面积缩放", "both": "质心+面积"}

ov = read("config_comparison_overall.csv")
L = {(r["experiment"], r["config"]): r for r in ov}
scale = read("config_comparison_scale_groups.csv")
Ls = {(r["experiment"], r["config"], r["quartile"]): r for r in scale}
th_opt = read("threshold_optimal_by_group.csv")
th = read("threshold_scan.csv")
Lt = {(r["experiment"], r["quartile"], float(r["threshold"])): r for r in th}
reg = read("regression_bland_altman.csv")
LR = {(r["experiment"], r["measure"]): r for r in reg}
soft = read("soft_vs_binary_area.csv")
LS = {r["experiment"]: r for r in soft}
corr = read("ideal_correction_metrics.csv")
LC = {(r["experiment"], r["variant"]): r for r in corr}
dec = read("ideal_correction_decomposition.csv")
LD = {r["experiment"]: r for r in dec}

md = []
md += ["# analysis_v3：机制验证实验汇总", "",
       "仅使用 rim、origa、refuge、g1020、chaksu 五个单库模型的最佳权重及各自验证集，共 620 张视杯有效样本；未进行新训练、未修改模型架构、未评估测试集。所有置信区间均为 **5000 次重复图像组（原始图像 SHA256 / ROI SHA256 合并组）Bootstrap 95% 置信区间**。", "",
       "## 1. 推断配置比较（原始/TTA 概率与 OC×OD 后处理）", "",
       "- 概率定义：保存每张验证样本的原始单次前向 sigmoid 概率图与 3 视图（原图、水平翻转、垂直翻转）平均概率图；四种配置分别为独立 0.5 阈值下的无 TTA、仅 TTA、仅 OC×OD（OC 概率×OD 概率再 0.5 阈值）、TTA+OC×OD。",
       "- 概率图已保存至本地 `analysis_v3/private/prob_maps/`（每张 `anon_XXXX.npz` 含 `raw_prob`、`tta_prob`，形状 2×256×256 float32，通道 0=OC、1=OD）；按要求未上传。", "",
       "### 1.1 五库汇总（pooled_source，n=620）", "",
       "| 配置 | OC Dice | OC ASSD | OC HD95 | vCDR MAE | 有符号面积误差(px) | 有符号相对面积误差 |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for cfg in ("no_tta", "tta_only", "ocxod_only", "tta_ocxod"):
    r = L[("pooled_source", cfg)]
    md.append(f"| {CFG_LABEL[cfg]} | {f3(r['oc_dice_mean'])} [{f3(r['oc_dice_ci_low'])},{f3(r['oc_dice_ci_high'])}] | "
              f"{f3(r['oc_assd_mean'],3)} [{f3(r['oc_assd_ci_low'],3)},{f3(r['oc_assd_ci_high'],3)}] | "
              f"{f3(r['oc_hd95_mean'],3)} [{f3(r['oc_hd95_ci_low'],3)},{f3(r['oc_hd95_ci_high'],3)}] | "
              f"{f3(r['vcdr_mae_mean'])} | {f3(r['signed_area_px_mean'],1)} | {f3(r['signed_rel_area_mean'])} |")
md += ["", "### 1.2 各数据集 OC Dice", "",
       "| 实验 | 无TTA | 仅TTA | 仅OC×OD | TTA+OC×OD |", "|---|---:|---:|---:|---:|"]
for e in EXPS:
    md.append("| " + e + " | " + " | ".join(f3(L[(e, c)]["oc_dice_mean"]) for c in ("no_tta", "tta_only", "ocxod_only", "tta_ocxod")) + " |")
md += ["", "### 1.3 四个视杯高度四分位分组的有符号相对面积误差（pooled_source）", "",
       "| 配置 | Q1(小杯) | Q2 | Q3 | Q4(大杯) |", "|---|---:|---:|---:|---:|"]
for cfg in ("no_tta", "tta_only", "ocxod_only", "tta_ocxod"):
    md.append(f"| {CFG_LABEL[cfg]} | " + " | ".join(f3(Ls[("pooled_source", cfg, q)]["signed_rel_area_mean"]) for q in ("Q1", "Q2", "Q3", "Q4")) + " |")
md += ["", "要点：",
       "- TTA 在五库汇总上有稳定的小幅增益：Dice +0.0014（0.8974→0.8988）、ASSD −0.065 px、HD95 −0.16 px、vCDR MAE −0.0005、有符号相对面积误差 +0.0405→+0.0337（过分割减轻）；分库看 origa/refuge 增益较明显，rim Dice 反而 −0.003、g1020 基本不变。",
       "- OC×OD 乘积后处理在本批 620 张验证样本上对 OC Dice/ASSD/HD95/vCDR 的影响几乎为 0（变化 <0.0002 Dice、<0.004 px ASSD），有符号相对面积误差仅减少约 0.0002–0.0018；说明在本数据上该后处理并非主要误差来源。",
       "- 四个尺度分组中，TTA 主要缓解 Q1 小杯过分割（Q1 有符号相对面积误差 +0.1865→+0.1742），对 Q4 大杯的轻微欠分割几乎没有改变（−0.0586→−0.0623）；其余数据集细节见 `config_comparison_overall.csv` 与 `config_comparison_scale_groups.csv`。", "",
       "## 2. OC 阈值扫描（OD 固定 0.50；TTA 概率）", "",
       "- 扫描范围 OC 阈值 0.20–0.80，步长 0.05（13 个阈值）；使用 TTA 平均概率、OC 通道独立阈值化（本扫描不叠加 OC×OD 乘积约束，以免与实验一混淆）；四分位按各数据集/五库池化后的视杯高度划分。",
       "- 分组最优阈值仅作为诊断上限，**不用于正式推理**。", "",
       "### 2.1 pooled_source 阈值响应（Q1 小杯过分割与 Q4 大杯欠分割）", "",
       "| 阈值 | Q1 Dice | Q1 过分割率(>5%) | Q1 欠分割率(<-5%) | Q1 有符号相对面积误差 | Q4 Dice | Q4 过分割率(>5%) | Q4 欠分割率(<-5%) | Q4 有符号相对面积误差 |",
       "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for t in (0.20, 0.35, 0.50, 0.65, 0.80):
    q1 = Lt[("pooled_source", "Q1", float(t))]
    q4 = Lt[("pooled_source", "Q4", float(t))]
    md.append(f"| {t:.2f} | {f3(q1['dice_mean'])} | {f3(q1['over5_mean'],3)} | {f3(q1['under5_mean'],3)} | {f3(q1['signed_rel_area_mean'])} | "
              f"{f3(q4['dice_mean'])} | {f3(q4['over5_mean'],3)} | {f3(q4['under5_mean'],3)} | {f3(q4['signed_rel_area_mean'])} |")
md += ["", "### 2.2 分组诊断最优阈值（仅诊断上限）", "",
       "| 实验 | 分组 | 最优阈值 | 最优 Dice | 阈值0.50 Dice | Dice 增益 | 最优时过分割率 | 最优时欠分割率 |",
       "|---|---|---:|---:|---:|---:|---:|---:|"]
for r in th_opt:
    if r["quartile"] in ("ALL", "Q1", "Q4"):
        md.append(f"| {r['experiment']} | {r['quartile']} | {f3(r['optimal_threshold_diagnostic_only'],2)} | {f3(r['dice_at_optimal'])} | {f3(r['dice_at_0.50'])} | {f3(r['dice_gain_vs_0.50'])} | {f3(r['over5_rate_at_optimal'],3)} | {f3(r['under5_rate_at_optimal'],3)} |")
md += ["", "要点：",
       "- 小杯(Q1)倾向更高阈值（0.75–0.80）来抑制过分割：pooled Q1 阈值 0.50→0.80 时过分割率 0.632→0.432、有符号相对面积误差 +0.174→+0.053，但欠分割率 0.181→0.387，Dice 先升后在 0.80 达 0.8644（诊断最优 0.75，增益仅 +0.0055）。",
       "- 大杯(Q4)相反，倾向更低阈值（0.20–0.35）来缓解欠分割：pooled Q4 阈值 0.50→0.20 时欠分割率 0.445→0.258、有符号相对面积误差 −0.062→+0.005，但过分割率 0.148→0.394；诊断最优阈值 0.25（Dice 0.9190，较 0.50 高 0.0044）。",
       "- 各库最优阈值受样本量与分布影响不同（如 g1020 Q1 最优 0.80、origa/refuge/g1020 Q4 最优 0.20），且增益普遍 <0.02 Dice；单一全局阈值无法同时最优兼顾小杯与大杯，分组最优阈值不能直接外推为正式推理阈值。完整 13×5 分组曲线数据见 `threshold_scan.csv`。", "",
       "## 3. 预测测量与真实测量的一致性及软/硬面积差", "",
       "标准预测配置为 TTA+OC×OD、0.5 阈值；回归为 OLS（预测 = 截距 + 斜率×真实），Bland–Altman 偏差 = 预测 − 真实。", "",
       "### 3.1 五库汇总回归与 Bland–Altman（pooled_source，n=620）", "",
       "| 指标 | 斜率 [95% CI] | 截距 [95% CI] | R² [95% CI] | 平均偏差(预测−真实) [95% CI] | 95% LoA | Pearson r |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for m, label in [("cup_area", "视杯面积(px)"), ("cup_height", "视杯高度(px)"), ("area_cdr", "面积杯盘比"), ("vertical_cdr", "垂直杯盘比")]:
    r = LR[("pooled_source", m)]
    md.append(f"| {label} | {f3(r['slope'],3)} [{f3(r['slope_ci_low'],3)},{f3(r['slope_ci_high'],3)}] | "
              f"{f3(r['intercept'],3)} [{f3(r['intercept_ci_low'],3)},{f3(r['intercept_ci_high'],3)}] | "
              f"{f3(r['r2'],3)} [{f3(r['r2_ci_low'],3)},{f3(r['r2_ci_high'],3)}] | "
              f"{f3(r['mean_bias'],3)} [{f3(r['mean_bias_ci_low'],3)},{f3(r['mean_bias_ci_high'],3)}] | "
              f"[{f3(r['loa_lower'],2)}, {f3(r['loa_upper'],2)}] | {f3(r['pearson_r'],3)} |")
md += ["", "### 3.2 各数据集 R² 概览", "",
       "| 实验 | 视杯面积 R² | 视杯高度 R² | 面积CDR R² | 垂直CDR R² |", "|---|---:|---:|---:|---:|"]
for e in EXPS:
    md.append("| " + e + " | " + " | ".join(f3(LR[(e, m)]["r2"],3) for m in ("cup_area", "cup_height", "area_cdr", "vertical_cdr")) + " |")
md += ["", "要点：",
       "- 四类预测测量与真实值相关较强（pooled r 0.85–0.89，R² 0.72–0.78），但 **OLS 斜率均明显小于 1（0.76–0.81）且截距为正**，存在典型的向均值收缩/校准偏差：小视杯倾向被高估、大视杯被低估。",
       "- 各数据集异质性大：origa 的斜率仅约 0.51–0.53、R² 0.41–0.45、面积偏差 −275.8 px（系统性低估大杯），rim R² 最高（0.90–0.98，但仅 24 张），g1020 斜率 0.63–0.66、R² 0.62–0.64；chaksu 面积平均偏差 +99.6 px（高估）。",
       "- Bland–Altman 平均偏差 pooled 接近 0（面积 −16.1 px、高度 −0.35 px、垂直CDR 0.000），但个体差异 LoA 很宽（面积约 ±2.2k px、高度约 ±18 px、CDR 约 ±0.11），平均偏差 CI 均覆盖或接近 0，说明误差主要体现为个体离散和回归斜率 <1，而非统一平移偏差。", "",
       "### 3.3 软概率面积与二值化面积差异", "",
       "| 实验 | 软面积(最终概率 p_OC×p_OD 求和) | 软面积(仅 p_OC 求和) | 二值面积 | 软−二值(最终) [95% CI] | 软/二值比 |",
       "|---|---:|---:|---:|---:|---:|"]
for e in EXPS:
    r = LS[e]
    md.append(f"| {e} | {f3(r['soft_area_final_mean'],1)} | {f3(r['soft_area_oc_tta_mean'],1)} | {f3(r['binary_area_mean'],1)} | "
              f"{f3(r['soft_minus_binary_mean'],1)} [{f3(r['soft_minus_binary_ci_low'],1)},{f3(r['soft_minus_binary_ci_high'],1)}] | {f3(r['ratio_soft_to_binary_mean'],4)} |")
md += ["", "要点：软概率面积（最终概率 p_OC×p_OD）比二值化面积略大且稳定：pooled 平均 +22.1 px（95% CI [20.3, 24.0]），比值 1.0055（+0.55%），平均绝对差 23.5 px；rim 差异最大（+48.5 px，+4.0%，小目标边界概率扩散相对影响更大），其余库 +0.33%～+0.56%。仅 p_OC 概率和比二值面积高约 1.0%（+55 px）。", "",
       "## 4. 理想几何校正（质心对齐、面积等比例缩放、两者联合）", "",
       "仅用于离线诊断：校正对象为标准配置（TTA+OC×OD）的预测视杯二值掩膜；面积缩放围绕预测质心按 √(GT面积/预测面积) 等比例缩放并取整到目标像素数；质心对齐按四舍五入整数像素平移；两者联合为先面积缩放再平移质心。", "",
       "### 4.1 五库汇总（pooled_source）", "",
       "| 变体 | OC Dice [95% CI] | OC ASSD(px) | OC HD95(px) | 质心偏移(px) | 绝对相对面积误差 |",
       "|---|---:|---:|---:|---:|---:|"]
for var in ("baseline", "centroid", "area", "both"):
    r = LC[("pooled_source", var)]
    md.append(f"| {VAR_LABEL[var]} | {f3(r['dice_mean'])} [{f3(r['dice_ci_low'])},{f3(r['dice_ci_high'])}] | "
              f"{f3(r['assd_mean'],3)} [{f3(r['assd_ci_low'],3)},{f3(r['assd_ci_high'],3)}] | "
              f"{f3(r['hd95_mean'],3)} | {f3(r['centroid_offset_px_mean'],3)} | {f3(r['abs_rel_area_error_mean'])} |")
d = LD["pooled_source"]
md += ["", "### 4.2 误差来源分解（pooled_source；正值=改善）", "",
       "| 指标 | 仅质心(平移误差) | 仅面积(尺度误差) | 联合校正 | 交互项 | 剩余形状误差 |",
       "|---|---:|---:|---:|---:|---:|"]
for metric, label in [("dice", "Dice 提升"), ("assd", "ASSD 降低(px)"), ("hd95", "HD95 降低(px)")]:
    prefix = f"{metric}_gain" if metric == "dice" else f"{metric}_reduction"
    md.append(f"| {label} | {f3(d[prefix + '_centroid_mean'])} [{f3(d[prefix + '_centroid_ci_low'])},{f3(d[prefix + '_centroid_ci_high'])}] | "
              f"{f3(d[prefix + '_area_mean'])} [{f3(d[prefix + '_area_ci_low'])},{f3(d[prefix + '_area_ci_high'])}] | "
              f"{f3(d[prefix + '_both_mean'])} [{f3(d[prefix + '_both_ci_low'])},{f3(d[prefix + '_both_ci_high'])}] | "
              f"{f3(d[prefix + '_interaction_mean'])} | {f3(d[prefix + '_residual_mean'])} |")
md += ["", f"初始平均质心偏移 {f3(d['initial_centroid_offset_mean_px'],2)} px（95% CI [{f3(d['initial_centroid_offset_ci_low'],2)}, {f3(d['initial_centroid_offset_ci_high'],2)}]），初始平均绝对相对面积误差 {f3(d['initial_abs_rel_area_error_mean'])}（95% CI [{f3(d['initial_abs_rel_area_error_ci_low'])}, {f3(d['initial_abs_rel_area_error_ci_high'])}]）。联合校正后：质心偏移 {f3(d['after_both_centroid_offset_px_mean'],3)} px，面积误差 0，剩余 Dice 差距 {f3(d['dice_gain_residual_mean'])}（即 Dice 0.9620 距 1 的剩余），剩余 ASSD {f3(d['assd_after_both_mean'],2)} px、HD95 {f3(d['hd95_after_both_mean'],2)} px。",
       "", "### 4.3 各数据集 Dice 变化（原始 → 质心 → 面积 → 联合）", "",
       "| 实验 | 原始 | 质心对齐 | 面积缩放 | 质心+面积 |", "|---|---:|---:|---:|---:|"]
for e in EXPS:
    md.append("| " + e + " | " + " | ".join(f3(LC[(e, v)]["dice_mean"]) for v in ("baseline", "centroid", "area", "both")) + " |")
md += ["", "要点：",
       "- 联合校正带来最大提升：pooled Dice +0.0632（0.8988→0.9620），ASSD −2.38 px（3.86→1.48），HD95 −4.82 px（8.05→3.23）；单独校正的贡献量级相近（Dice 质心 +0.0216、面积 +0.0254），两者联合有正交互（+0.0163 Dice），说明平移误差和尺度误差同时存在且共同限制了 Dice。",
       "- 分数据集看，g1020 的联合 Dice 增益最大（0.8641→0.9558，+0.0917），origa +0.0660（0.8962→0.9622），chaksu 因基线最高增益较小（0.9260→0.9637，+0.0377）；校正后各库 Dice 均达到 0.94–0.97。",
       "- 即使同时去除质心与面积误差，剩余形状误差仍对应 Dice 3.8 个百分点（ASSD 1.48 px、HD95 3.23 px），这是形状/边界细节不可由简单刚体+缩放校正消除的部分。", "",
       "## 5. 文件清单与限制", "",
       "- 脚本：`analysis_v3/common.py`、`analysis_v3/extract_probabilities.py`、`analysis_v3/mechanism_analysis.py`、`analysis_v3/build_report_v3.py`",
       "- 汇总 CSV：`config_comparison_overall.csv`、`config_comparison_scale_groups.csv`、`threshold_scan.csv`、`threshold_optimal_by_group.csv`、`regression_bland_altman.csv`、`soft_vs_binary_area.csv`、`ideal_correction_metrics.csv`、`ideal_correction_decomposition.csv`",
       "- 统计图：`config_comparison.png`、`config_scale_signed_error.png`、`threshold_dice_curves.png`、`threshold_signed_error_curves.png`、`threshold_over_under_rates.png`、`reg_scatter_*.png`、`reg_bland_altman_*.png`、`soft_vs_binary_area.png`、`ideal_corrections.png`、`ideal_correction_decomposition.png`",
       "- 仅本地私有（未提交）：`analysis_v3/private/prob_maps/anon_XXXX.npz`（620 个样本原始与 TTA 概率图）、`private/sample_index.csv`、`private/per_image_mechanism.csv`（含逐图身份信息，已被 `.gitignore` 排除）。",
       "- Bootstrap：每个数据集内部及五库汇总层面均按重复图像组（原图 SHA256 与 ROI SHA256 合并组）重采样 5000 次；无重复组的样本为单样本组。",
       "- 限制：验证集样本量有限（尤其 rim n=24、origa n=97），分组最优阈值仅来自验证集诊断，不能作为正式推理阈值；理想校正使用真实标注，仅用于误差归因，不是可部署方法；不同数据集间域差异较大，五库汇总结果需结合分库结果解读。"]
(OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("wrote", OUT / "summary.md")
