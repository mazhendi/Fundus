# FundusDG · 视杯与视盘跨域分割基线

沿用 [CDFE-Net 的 MiT-B2](https://github.com/labiip/CDFE-Net) 编码器，配合独立实现的四尺度融合头和 BCE + soft Dice 损失。用于建立跨域对照，尚未实现原文的结构与风格解耦。仅供研究。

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

## 结果口径

- best-test/images.csv 为逐图明细，summary.json 为汇总。PNG 从左到右为输入、标注和预测，黄色为 OC，青色为 OD。
- 两通道独立以 0.5 为阈值，不做包含关系修正。outside_fraction 为预测杯在预测盘外的面积占预测杯的比例。
- Dice、IoU 逐图计算。HD95 取两个方向边界距离第 95 百分位的最大值，ASSD 取两个方向均值的平均。单位为缩放后 ROI 的像素，仅比较相同分辨率。两侧均空时重叠记 1、距离记 0，单侧为空时重叠记 0、距离记网格对角线。
- vCDR 使用垂直包围盒高度比。预测盘或标注盘为空时该图不计入 vCDR MAE，另报有效样本数和预测空杯、空盘比例。该流程评估已裁剪 ROI，未覆盖全图自动定位。

## 代码结构

数据入口为 prepare_data.py 和 check_data.py，划分与增强在 fundus_data.py。模型、初始化与损失在 model.py。train.py 负责训练与断点，train_all_domains.py 负责四域调度。评估入口为 evaluate.py，指标和轮廓绘制在 metrics.py。
