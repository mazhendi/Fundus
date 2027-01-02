# Fundus Plan B 实验数据重叠核查与视杯误差深入分析（analysis_v2）

分析对象：六个单库监督实验（rim/drishti/origa/refuge/g1020/chaksu）与五源联合零样本 Drishti 留出实验（zero_drishti）。全部仅使用 `research/od-oc-dg` 现有模型与验证集推理；未训练新模型、未修改模型架构、未访问测试集标签。

## 1. 数据划分重叠核查（overlap_matrix.csv）

- 七组实验各自内部 train / validation / test 之间按文件路径、原图 SHA-256、ROI 像素 SHA-256 三种口径的重叠全部为 **0**（见 `split_internal_overlap.csv`）。
- 五源联合（zero_drishti）的 train/validation 与单库实验划分存在系统性对应关系：

| 单库实验 | 拆分 | n | 与 zero_train 重叠(path/sha256/ROI) | 与 zero_val 重叠(path/sha256/ROI) |
|---|---|---:|---:|---:|
| rim | train | 111 | 111/111/111 | 0/0/0 |
| rim | validation | 24 | 24/24/24 | 0/0/0 |
| rim | test | 24 | 0/0/0 | 24/24/24 |
| drishti | train | 71 | 0/0/0 | 0/0/0 |
| drishti | validation | 14 | 0/0/0 | 0/0/0 |
| drishti | test | 16 | 0/0/0 | 0/0/0 |
| origa | train | 455 | 455/455/455 | 0/0/0 |
| origa | validation | 97 | 97/97/97 | 0/0/0 |
| origa | test | 98 | 0/0/0 | 98/98/98 |
| refuge | train | 840 | 840/840/840 | 0/0/0 |
| refuge | validation | 180 | 180/180/180 | 0/0/0 |
| refuge | test | 180 | 0/0/0 | 180/180/180 |
| g1020 | train | 714 | 714/714/714 | 0/0/0 |
| g1020 | validation | 153 | 153/153/153 | 0/0/0 |
| g1020 | test | 153 | 0/0/0 | 153/153/153 |
| chaksu | train | 941 | 941/937/940 | 0/0/0 |
| chaksu | validation | 201 | 201/199/201 | 0/0/0 |
| chaksu | test | 203 | 1/1/1 | 202/201/202 |

要点：
- 对 rim、origa、refuge、g1020：单库 train 与 validation 的全部图像均出现在五源联合训练集 zero_train 中；单库 test 全部等于（或几乎等于）联合验证集 zero_val。
- 对 Chaksu：单库 train+validation 按路径全部在 zero_train 中（哈希口径有 4 条以内差异，源于重复图像分组边界）；单库 test 203 张中 202 张在 zero_val、1 张落入 zero_train，对应 zero_val 少 1 条的状态。
- 对 Drishti：单库 train/validation/test 与 zero_train、zero_val 重叠均为 0（Drishti-GS 整库被留作零样本目标域）。
- 因此 zero_drishti 的 validation 实际等同于五个源数据集的池化测试集，而单库验证集实际包含在 zero_train 中；解读单库验证结果与零样本验证结果时应考虑这一划分关系。
- `overlap_pairwise_roi_hash.csv` 给出全部集合两两之间的 ROI 哈希重叠计数矩阵；`overlap_heatmap.png` 为可视化。

## 2. 视杯分割误差深入分析（五个源数据集单库验证集，共 655 张，OC 有效 620 张）

详细结果、定义与全部表格见 `cup_error_summary.md` 及对应 CSV；以下为要点汇总。

### 2.1 视杯高度四分位分组（pooled_source）

| 分组 | n | 杯高范围(px) | OC Dice | HD95 | ASSD | 绝对面积误差(px) | 相对面积误差(有符号) | 绝对相对面积误差 | 质心偏移(px) | vCDR MAE | ASSD/OD直径 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL | 620 | 23.0–145.0 | 0.899 | 8.05 | 3.86 | 703.0 | 0.0336 | 0.1419 | 3.92 | 0.0404 | 0.0239 |
| Q1 | 155 | 23.0–72.0 | 0.859 | 8.32 | 4.17 | 628.4 | 0.1738 | 0.2343 | 4.32 | 0.0443 | 0.0273 |
| Q2 | 155 | 73.0–84.0 | 0.907 | 7.64 | 3.50 | 546.2 | 0.0216 | 0.1140 | 3.97 | 0.0345 | 0.0216 |
| Q3 | 155 | 84.0–95.0 | 0.915 | 7.66 | 3.56 | 656.6 | 0.0029 | 0.1102 | 3.73 | 0.0345 | 0.0215 |
| Q4 | 155 | 95.0–145.0 | 0.914 | 8.57 | 4.18 | 980.6 | -0.0640 | 0.1091 | 3.68 | 0.0484 | 0.0254 |

### 2.2 掩膜扰动自然敏感性（pooled_source，Dice 均值）

| 操作 | k=1 | k=2 | k=4 | k=6 | k=8 |
|---|---:|---:|---:|---:|---:|
| 平移（四方向平均） | 0.9833 | 0.9666 | 0.9333 | 0.9001 | 0.8671 |
| 膨胀 | 0.9763 | 0.9535 | 0.9062 | 0.8592 | 0.8178 |
| 腐蚀 | 0.9755 | 0.9504 | 0.8945 | 0.8322 | 0.7709 |

### 2.3 控制视杯高度后的偏相关（边界对比度 vs 指标，Bootstrap 95% CI）

| 实验 | OC Dice r [95% CI] | OC ASSD r [95% CI] | OC HD95 r [95% CI] |
|---|---|---|---|
| rim | 0.692 [0.491, 0.846] | -0.705 [-0.850, -0.507] | -0.657 [-0.812, -0.455] |
| origa | 0.045 [-0.170, 0.334] | -0.016 [-0.325, 0.194] | -0.026 [-0.294, 0.192] |
| refuge | 0.042 [-0.140, 0.221] | -0.029 [-0.206, 0.157] | -0.057 [-0.256, 0.163] |
| g1020 | 0.274 [0.118, 0.404] | -0.290 [-0.414, -0.132] | -0.262 [-0.393, -0.097] |
| chaksu | 0.263 [0.082, 0.403] | -0.284 [-0.432, -0.073] | -0.340 [-0.459, -0.168] |
| pooled_source | 0.145 [0.061, 0.232] | -0.130 [-0.225, -0.047] | -0.169 [-0.252, -0.083] |

### 2.4 视杯边界四区域误差要点（pooled_source，像素级）

| 区域 | 边界像素数 | 绝对误差均值(px) | P95(px) | 有符号偏移均值(px) | 正偏移比例(GT在外) | 误差量占比 |
|---|---:|---:|---:|---:|---:|---:|
| up | 36965 | 3.797 | 10.20 | 0.355 | 0.463 | 0.243 |
| down | 36975 | 3.905 | 10.77 | 0.646 | 0.478 | 0.250 |
| left | 36495 | 4.155 | 12.04 | 0.138 | 0.455 | 0.263 |
| right | 36496 | 3.845 | 10.00 | 0.584 | 0.480 | 0.243 |

各实验分区域结果见 `regional_boundary_errors.csv`；逐图明细仅保存在本地 `private/`，不提交 GitHub。

## 3. 输出文件
- 脚本：`analysis_v2/overlap_analysis.py`、`analysis_v2/cup_error_analysis.py`、`analysis_v2/build_report.py`
- 汇总 CSV：`overlap_matrix.csv`、`split_internal_overlap.csv`、`overlap_pairwise_roi_hash.csv`、`cup_size_quartiles.csv`、`perturbation_sensitivity.csv`、`partial_correlations.csv`、`regional_boundary_errors.csv`
- Markdown：`summary.md`（本文件）、`cup_error_summary.md`
- 统计图：`overlap_heatmap.png`、`cup_size_quartiles.png`、`perturbation_sensitivity.png`、`partial_correlations.png`、`regional_boundary_errors.png`
- 未上传：任何眼底图像、模型权重、逐图身份信息或患者信息；`private/` 已被 `.gitignore` 排除。
