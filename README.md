# FundusDG · 视杯与视盘跨域分割基线

沿用 [CDFE-Net 的 MiT-B2](https://github.com/labiip/CDFE-Net) 编码器，配合独立实现的四尺度融合头和 BCE + soft Dice 损失。用于建立跨域对照，尚未实现原文的结构与风格解耦。仅供研究。

## 方案 B · 单数据集监督分割与零样本泛化

参考 [WHiMD-Net，KBS，第 4.3 节](https://doi.org/10.1016/j.knosys.2026.117512) 的实验方案。保留 MiT-B2、BCE + Dice 和已裁剪 ROI。新环境先按下方 WSL2 和数据准备步骤安装依赖。已跑过 A0 的环境可直接执行。

### 快速消融

```bash
python plan_b.py datasets/Fundus
```

默认只训练一个 RIM-ONE-r3 模型，按验证集 mean Dice 保存 best.pt。训练不评估测试集。冻结方案后在原训练命令末尾加 `--test`，只加载 best.pt，输出逐图指标和汇总。使用 `--dry-run` 只检查划分，使用 `--resume` 从 last.pt 恢复原定训练，余弦周期固定，不要改总轮数。每个新变体使用不同的 `--out`。

| 单库模式 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: |
| `--dataset rim` | 111 | 24 | 24 |
| `--dataset drishti` | 70 | 15 | 16 |
| `--dataset refuge` | 560 | 120 | 120 |

每个数据集合并 DoFE 的 train 和 test 后独立随机重划约 70/15/15。REFUGE 合并 Domain3 和 Domain4，共 800 张。旧测试图可能进入新训练集，保留原文件和 LODO 结果，但两套实验不能混报、复用训练断点或直接比较。每次均由 ImageNet 编码器初始化。比较不同变体时保持 `--split-seed 1337` 固定，只改变训练种子 `--seed`，例如 1337、2025、3407。

默认按图像划分，无法保证患者独立。若有可靠的患者表，传入 `--patients datasets/patients.csv`。CSV 两列为 `image,patient_id`，前者是相对于数据根目录的图像路径，后者使用跨库一致且去标识化的患者编号。同一编号整组划分，图像数会随之变化。缺失映射或跨集合患者重叠时停止。请勿上传患者表。另用 check_data.py 检查 DoFE 的重复图像。

### 一次训练，整库留出

```bash
python plan_b.py datasets/Fundus --mode zero
python plan_b.py datasets/Fundus --mode zero --test
```

默认每个源库单独保留约 15% 验证，其余混合训练。RIM-ONE 和 REFUGE 共 815 张训练、144 张验证。Drishti-GS 全部 101 张只用于测试，不参与参数更新、归一化统计或选模。训练前只登记目标文件清单并检查划分。可用 `--dataset` 切换留出库，`--sources` 显式指定源库。此前已看过旧实验结果，正式外部验证宜另留未经调参的新数据。

可选的 origa、g1020、chaksu 需自行按授权准备，每库置于 `datasets/Fundus/<库名>/ROIs/{image,mask}`，同名 PNG、尺寸一致，掩膜统一为杯 0、盘沿 128、背景 255。请先核验标签方向、重复样本及患者信息。准备好后可指定 `--mode zero --dataset drishti --sources rim refuge origa g1020 chaksu`。代码不下载额外数据，不做全图定位或真实标注回退，默认实验和论文的训练库、预训练权重及增强有差异。

### 训练与评估设置

- 默认 256×256，50 轮，batch 8，AdamW，初始学习率 2e-4，余弦下限 1e-6，权重衰减 1e-4，梯度裁剪 1.0，CUDA 自动混合精度。可用 `--patience 15` 开启早停，默认关闭。
- 默认用 4 个进程一次性读取并缓存训练与验证张量，每张 256 ROI 约占 1.25 MiB 主存。内存有限用 `--no-cache`，多进程受限用 `--workers 0`。每轮重新生成同步几何增强，含水平及垂直翻转、直角旋转、仿射旋转、平移和缩放，另加亮度和对比度扰动。未加入论文的弹性变形、网格畸变和 CLAHE。可用 `--augment flip` 或 `--augment none` 做对照。
- 验证和测试均将原图、水平翻转和垂直翻转的预测还原后平均概率，再将视杯概率乘以视盘概率，按 0.5 二值化。可用 `--no-tta` 关闭三次推理，保留概率约束。比较时保持推理口径一致。旧 LODO 仍为独立阈值。
- 默认输出 `runs/plan_b/intra-rim/split1337-seed1337/`。run.json 保存配置与三份清单，history.json 记录学习率、训练及验证耗时（不含载入和存盘）。加 `--tensorboard` 记录曲线。测试文件位于 best-test/，涵盖 Dice、IoU、HD95、ASSD、vCDR 误差和按杯高分组的统计。

## 在 WSL2 开始

在 Ubuntu 的 Linux 文件系统中运行。先用 nvidia-smi 检查 Windows 驱动和 WSL GPU 支持。以下示例使用 Python 3.10–3.12、CUDA 12.4 版 PyTorch 和单张 RTX 4090。

```bash
git clone -b research/od-oc-dg https://github.com/mazhendi/Fundus.git
cd Fundus
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python setup_encoder.py
python -m unittest -v
```

setup_encoder.py 从固定版本下载编码器，核验 SHA-256 后移除两个未使用的导入。合成测试覆盖参数更新、源域选模、保存、续训、加载、目标域隔离和指标边界条件。没有 CUDA 时自动使用 CPU。

## 数据准备

使用 [DoFE 作者发布的数据](https://github.com/emma-sjwang/Dofe)，请遵守各数据集及上游代码的使用条件。准备脚本从 Google Drive 下载约 2.34 GB 的压缩包，仅提取 ROI 和相应掩膜，并验证 2,120 个文件的联合 SHA-256。已有数据时跳过准备，直接检查。

```bash
python prepare_data.py
python check_data.py datasets/Fundus
```

如果下载受限，可以从[原始链接](https://drive.google.com/file/d/1p33nsWQaiZMAgsruDoJLyatoq5XAH-TH/view?usp=sharing)下载，再执行 `python prepare_data.py --zip /path/to/Fundus-doFE.zip`。解压目录遵循 `datasets/Fundus/Domain{1,2,3,4}/{train,test}/ROIs/{image,mask}`。检查包括尺寸、配对、灰度值和像素级重复。患者级重复需另查。不要上传数据、权重或含眼底图像的结果目录。

| 域 | 数据 | train | test |
|---|---|---:|---:|
| 1 | Drishti-GS | 50 | 51 |
| 2 | RIM-ONE-r3 | 99 | 60 |
| 3 | REFUGE train | 320 | 80 |
| 4 | REFUGE val | 320 | 80 |

每折只取三个源域的 train，逐域固定种子打乱并留出约 10% 验证。按验证集逐图 OC、OD Dice 的均值选模。目标域只评估 test。Domain4 为目标时训练 422 张，验证 47 张，测试 80 张。标签 0 为杯，128 为盘沿，255 为背景。OD 包含 OC。输入缩放到 [-1,1]，训练使用同步水平翻转。

## 先运行一轮，再续训

```bash
python train.py datasets/Fundus --target 4 --weights imagenet --epochs 1 --batch 4 --workers 2 --tensorboard
python train.py datasets/Fundus --target 4 --weights imagenet --epochs 100 --batch 4 --workers 2 --tensorboard --resume
python train.py datasets/Fundus --target 4 --test runs/d4-seed1337/best.pt --visuals 8
```

默认分辨率 256，学习率 0.0001，AdamW，随机初始化。指定 imagenet 后自动下载 [MiT-B2 权重](https://github.com/bubbliiiing/segformer-pytorch/releases/tag/v1.0) 并校验哈希，忽略分类头后严格加载全部编码器参数。也可传入本地编码器 state_dict。CUDA 默认开启混合精度，--no-amp 可关闭。显存不足时先减小 batch。用 `tensorboard --logdir runs` 查看训练曲线。

每个实验保存 run.json（配置与划分）、history.json、best.pt 和 last.pt。续训使用同一输出路径和训练设置，--epochs 表示累计总轮数。从上个完整 epoch 恢复模型、优化器和梯度缩放器。每轮按种子与轮次重新初始化随机数，GPU 运算未强制完全确定性。重新实验请更换 --out。

## 四域实验

```bash
python train_all_domains.py datasets/Fundus --weights imagenet --epochs 100 --size 256 --batch 4 --workers 2 --tensorboard --out runs/lodo
```

依次训练四折，再加载各自 best.pt 评估。中断后在原命令末尾加 --resume，已有完整断点的折恢复，尚未开始的折从头训练。若在首轮保存前中断，请另选目录。改变 --seed 可重复实验。汇总见 summary-1337.json，按域等权计算宏平均，同时报告最差域的平均 Dice。

## 原四域 LODO 结果口径

- best-test/images.csv 为逐图明细，summary.json 为汇总。PNG 从左到右为输入、标注和预测，黄色为 OC，青色为 OD。
- 两通道独立以 0.5 为阈值，不做包含关系修正。outside_fraction 为预测杯在预测盘外的面积占预测杯的比例。
- Dice、IoU 逐图计算。HD95 取两个方向边界距离第 95 百分位的最大值，ASSD 取两个方向均值的平均。单位为缩放后 ROI 的像素，仅比较相同分辨率。两侧均空时重叠记 1、距离记 0，单侧为空时重叠记 0、距离记网格对角线。
- vCDR 使用垂直包围盒高度比。预测盘或标注盘为空时该图不计入 vCDR MAE，另报有效样本数和预测空杯、空盘比例。该流程评估已裁剪 ROI，未覆盖全图自动定位。

## 代码结构

数据入口为 prepare_data.py 和 check_data.py，划分与增强在 fundus_data.py。模型、初始化与损失在 model.py。train.py 负责训练与断点，train_all_domains.py 负责四域调度。评估入口为 evaluate.py，指标和轮廓绘制在 metrics.py。

## V1.1 分辨率与采样对照

沿用 A0 的 MiT-B2、ImageNet 初始化、四折划分、batch 4、学习率 1e-4、种子 1337 和每折 100 轮。A0 已在 results/lodo 归档，无需重训。

| 实验 | 输入边长 | 源域采样 | 验证和测试边长 |
| --- | ---: | --- | ---: |
| A0 | 256 | 随机 | 256 |
| A1 | 384 | 随机 | 256 |
| A2 | 512 | 随机 | 256 |
| A3 | 256 | 域均衡 | 256 |

在已有训练环境中运行三组实验，共 12 次训练。

```bash
python run_ablation.py datasets/Fundus
```

只跑一组可追加 `--experiments A1`。中断后追加 `--resume`，保持参数和路径一致。各组独立写入 `runs/v11/A1` 等目录，每组汇总见 `summary-1337.json`。单独使用 train.py 或 train_all_domains.py 时可指定 `--size 384 --eval-size 256` 或 `--size 256 --sampler balanced`，默认仍按输入尺寸评估、随机采样。

- 损失在输入分辨率计算。验证和测试时，从原始标注直接最近邻缩放至评估网格，模型 logits 双线性缩放后阈值化。旧断点沿用输入尺寸。
- A3 每轮抽样总数与 A0 一致，三个源域轮流出样，完整批次为 2/1/1。各域独立打乱，用尽再洗牌，小域可能重复，大域可能一轮未遍历完。逐轮轮换起始域。
- 每折 best-test/images.csv 增加标注与预测的杯盘高度，vcdr_bias 为预测值减标注值。scale_groups.json 按域内标注视杯高度升序、同高按文件名排序，首尾各取 floor(n/4) 张，其余归中组。少于 4 张时输出空对象。各组仅用于事后分析，选模仍只看源域验证集。
