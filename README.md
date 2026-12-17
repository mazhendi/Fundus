# FundusDG

视杯和视盘联合分割研究基线。使用 [CDFE-Net](https://github.com/labiip/CDFE-Net) 的 MiT-B2 编码器和独立实现的多尺度融合头。安装脚本固定上游版本并核对 SHA-256，移除两条未使用的导入。仓库不分发第三方模型源码、权重或患者图像。请遵守上游代码和数据的使用条款。

## WSL2 与 RTX 4090

在 Python 3.10–3.12 虚拟环境中执行。使用 CUDA 12.4 轮子前请确认 Windows 驱动兼容且 WSL 下 nvidia-smi 可用。

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python setup_encoder.py
python -m unittest -v
```

测试使用合成图执行一次参数更新、源域验证、保存和独立加载测试。训练完成前不会生成目标域数据。

## DoFE 数据和训练

从 [DoFE 作者仓库](https://github.com/emma-sjwang/Dofe) 获取 Fundus-doFE.zip，保留 Fundus/Domain{1,2,3,4}/{train,test}/ROIs/{image,mask} 目录和配对 PNG 文件名。图像缩放到正方形，掩膜使用最近邻插值。灰度 0、128、255 分别表示视杯、盘沿、背景。通道顺序为 OC、OD。

```bash
python train.py datasets/Fundus --target 4 --epochs 1 --batch 4
python train.py datasets/Fundus --target 4 --test runs/d4-seed1337/best.pt
```

将 target 改成 1 至 4 可切换留出域。每个源域按图像从 train 留出约 10% 作验证，按两类逐图 Dice 的平均值选模。正式研究前需额外核查患者级重复。测试仅在显式指定 --test 时读取目标域 test，报告逐图平均 Dice。更换 --out 以保留已有训练结果。

默认随机初始化，--weights 接受严格匹配的编码器 state_dict。默认一轮用于验证流程。尚未复现 CDFE-Net 的完整特征解耦、训练策略和论文指标。
