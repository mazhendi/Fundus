# FundusDG · 视杯与视盘跨域分割基线

沿用 [CDFE-Net 的 MiT-B2](https://github.com/labiip/CDFE-Net) 编码器，配合独立实现的四尺度融合头和 BCE + soft Dice 损失。用于建立跨域对照，尚未实现原文的结构与风格解耦。仅供研究。

## 方案 B · 单数据集监督分割与零样本泛化

参考 [WHiMD-Net，KBS，第 4.3 节](https://doi.org/10.1016/j.knosys.2026.117512) 的实验方案。保留 MiT-B2、BCE + Dice 和已裁剪 ROI。新环境先按下方 WSL2 和数据准备步骤安装依赖。已跑过 A0 的环境可直接执行。

### 六库 V2 单独替换 A 为 DWIM · 固定 50 轮（WSL / Linux）

```bash
python -m unittest test_d7 test_d7_abc_v2 test_six_d7_v2 test_dwim -v
python run_six_dwim.py --dry-run
python -u run_six_dwim.py --max-parallel 4
```

- 新入口 `d7_dwim` 只替换 F1、F2、F3 上的 ASIM，保留 V2 的 3×3 局部注意力上采样 B、AMSP 瓶颈 C 和原有解码器。启用 B 时，Query 与解码器拼接都使用同一条跳连输出。原 `d7_abc_v2` 仍可独立复现。
- A 用 1×1 卷积将通道压到原来的 1/4，再做正交 Haar 分解。LL 分别与 LH（水平边缘）、HL（垂直边缘）、HH 配对，使用 1×7、7×1、3×3 的独立深度卷积和 GELU。每对拼接两路绝对值，经过 1×1 卷积和两倍 sigmoid，拆出两路增益，初值均为 1。增益乘回带符号的响应。低频和高频分别拼接，用 1×1 卷积映射为一组 LL 与三组细节子带，Haar 逆变换后用 1×1 卷积恢复通道，不加外层残差。
- 首次预检应得到 48 组历史对照及 24 组新任务。读取原 Six4475 的划分、审计指纹、各组 `run.json`、50 轮 `history.json` 和存档 `runs/plan_b/six4475/optuna_v2/search01/controls.json`，存档位置可用 `--controls` 指定。核对最佳轮、样本数和 Dice，旧 IoU 和边界指标直接取自存档，无需重新加载旧权重。缺失或冲突时停止，不自动重训旧组。
- G1020、ORIGA、RIM、Drishti、REFUGE、Chákṣu 各新训 A、AB、AC、ABC。固定 MiT-B2 ImageNet 初始化、强增强、256×256、batch 8、AdamW、初始学习率 2e-4、50 轮余弦调度、四级监督 8/4/2/1、AMP、缓存、seed 292、split seed 1337。按验证 mean Dice 选最佳轮，用同一检查点核验三视图 TTA 结果。关闭早停、搜索与测试集评估。
- 用合成输入测速并检查显存余量，自动选择 1 至 4 路并行，训练遇到 CUDA OOM 时降并发重试。重跑同一命令可续训或复核已完成组。全部完成后用 `--report-only` 仅复核并重建报告。新结果独立写入 `runs/plan_b/six4475/d7_dwim_50/`，建议预留至少 15 GiB。
- `reports/<时间戳>/` 下的 `runs.csv` 为 24 组新结果。`v2_controls.csv` 保留原八组消融，`ablation.csv` 将原 D7、B、C、BC 与新四组组成同一张表。`comparison.csv` 对比原 D7，`marginal.csv` 给出 ABC 分别减去 BC、AC、AB 的变化。`vs_v2.csv` 逐库及六库等权宏平均比较 DWIM 与同组合 ASIM。`abc_ranks.csv` 在新旧两套八组消融内分别按未舍入的 OC Dice、OC IoU、OD Dice、OD IoU 统计 ABC 的名次，区分独占第一、并列第一和落后。

### 六库 D7 与 V2 全消融 · 100 轮上限，早停耐心值 30（WSL / Linux）

```bash
python -m unittest test_d7 test_d7_abc_v2 test_six_d7_v2 test_v2_es100 -v
python run_v2_es100.py --dry-run
python -u run_v2_es100.py --max-parallel 4
```

- 使用原 Six4475 单库划分，每库跑 D7、A、B、C、AB、AC、BC、ABC 共 8 组，完整 ABC 已包括在 48 组内。预检需要 `datasets/Six4475` 和 `runs/plan_b` 下原 MiT-B2 的划分记录及全部 48 组 50 轮 D7/V2 结果。首次预期看到 48 个只读对照和 48 个新任务。仅训练与验证。
- 与六库原实验共用 MiT-B2 ImageNet 初始化、强增强、AdamW、初始学习率 2e-4、batch 8、256×256、四级监督 8/4/2/1、AMP、缓存、三视图 TTA、seed 292 和 split seed 1337。新任务从头运行，余弦学习率按 100 轮计算，前 50 轮的学习率轨迹也会改变。每轮按验证集 OC 与 OD 的平均 Dice 选模，连续 30 轮未严格提高时停止。平分保留较早轮次，所有指标取自同一个最佳检查点。
- 用合成输入测量吞吐量和显存余量，自动选择 1 至 4 路并行。遇到 CUDA 显存不足时降低并发重试，单任务仍不足则停止。中断后重跑同一命令即可续训或复核已完成的结果。仅重建报告可用 `--report-only`。复用的是进程调度代码，不执行架构或超参数搜索。
- 输出根目录为 `runs/plan_b/six4475/d7_v2_es100_p30/`。每组日志与权重目录位于 `models/` 下，建议预留 30 GiB。每次运行在 `reports/<时间戳>/` 下单独汇总。先核验新结果，再用历史最佳权重复算旧验证指标。两组各自选择最佳轮次。
- `runs.csv` 与 `runs_50.csv` 记录实际轮数、最佳轮、末轮 mean Dice、早停标志、耗时及峰值显存。`ablation.csv`、`comparison.csv`、`marginal.csv` 分别给出新协议的各组结果、相对 D7 的差值和 ABC 去掉单模块前后的差值。`vs50.csv` 包含 48 对逐库结果和 8 对六库等权宏平均，计算新减旧，Dice 与 IoU 用百分点，ASSD 与 HD95 用像素，vCDR MAE 用原始差值。`abc_ranks.csv` 分别在两种协议内按未舍入的 OC/OD Dice 和 IoU 对 ABC 排名，区分独占第一、并列第一和落后。

### 七库完整模型 · V2 ABC（WSL / Linux）

只训练 `d7_abc_v2`，固定开启 A、B、C，使用下节 E1 配置。入口不接受模型、优化器、学习率或测试集评估开关。不会训练 D7 对照、单模块或其他候选组合。需要已有的 `datasets/Six4475` 和可用的 MiT-B2 ImageNet 权重。GAMMA 准备命令会复核已有数据，缺少时按下节说明下载并转换。建议为权重、日志和临时文件预留 8 GiB 以上。

```bash
python -m unittest test_mihi test_seven_v2 -v
python prepare_mihi_gamma.py
python run_seven_v2.py --dry-run
python -u run_seven_v2.py --max-parallel 4
```

- 七库各一次。Drishti-GS、RIM-ONE-r3、ORIGA、GAMMA 和 REFUGE 复用下节 E1 完整模型目录。REFUGE 只用预先固定的第 1 次分层划分（324/36/40），不执行或汇总其余四次。G1020 使用 714/153/153，Chákṣu 使用 941/201/203，沿用 Six4475 S11 及原有重复分组和缺失标注掩码，在 `supplement/e1/` 独立存放。预检应显示 7 个任务。不运行 NAS 或 Optuna。
- 所有任务使用 Adam，初始学习率 1e-4，50 轮，无早停，按验证集 OC 和 OD 平均 Dice 最高轮次选模。使用项目现有 ROI 与训练协议。Drishti-GS 和 GAMMA 各只有 5 张验证图，结果应结合样本量解释。留出测试图与旧实验的重叠限制见下节。
- 默认单卡自动并行。先实测合成输入下的显存余量与吞吐量，在接近最大吞吐量的方案中选择较低并发数，上限 4。可用 `--max-parallel 2` 限制并发，或指定 1 串行。显存不足时队列降低并发并重试，单任务仍不足时停止。不要与旧优化器队列同时运行。
- 默认根目录 `runs/plan_b/mihi_optimizer/`。预检固定清单并核对已有记录，配置不匹配时停止。相同命令可复用已核验的结果或继续未完成的训练。沿用队列的 `nas_score.json` 缓存名称，未启用架构搜索。每次训练的日志与权重目录同级。
- 单次实验汇总在 `reports/v2_abc_e1_seven_once/`，保留原有多次实验报告。跑完后检查 `runs.csv` 中 7 行的模型、划分指纹、最佳验证指标、耗时和显存。查看 `summary.csv` 的七库分项、前五库与补充两库各自的宏平均和七库等权宏平均。所有指标来自验证集。

### 独立的旧版优化器对照（run_mihi.py，七库单次实验无需执行）

按 [MiHi-Unet，表 1 与第 4.1–4.2 节](https://doi.org/10.1016/j.engappai.2026.114686) 设置训练池与测试池。论文没有给出验证集大小和随机抽样清单。本项目从各训练池固定留出约 10% 做验证，按原图和 ROI 哈希合并重复组，使用划分种子 1337。可复现下表的样本数和抽样规则，无法保证与作者逐图一致。

| 数据集 | 论文训练池 | 实际训练 | 验证 | 留出测试 | 来源与抽样 |
| --- | ---: | ---: | ---: | ---: | --- |
| Drishti-GS | 50 | 45 | 5 | 51 | 沿用 DoFE 的 train/test |
| RIM-ONE-r3 | 99 | 89 | 10 | 60 | 沿用 DoFE 的 train/test |
| REFUGE | 360 | 324 | 36 | 40 | 只用 Zeiss 400 张，每次测试抽青光眼 10、正常 30，验证抽 3、33 |
| ORIGA | 520 | 468 | 52 | 130 | 650 张随机划分 |
| GAMMA | 50 | 45 | 5 | 50 | 仅使用公开训练集的 100 张有标注眼底图 |

REFUGE 的 g0001–g0040 和 n0001–n0360 对应源文件的青光眼与正常目录。独立分层抽样 5 次，允许不同重复之间有重叠。每个重复内 8 组实验共用清单。每组独立用 ImageNet 权重初始化，只训练和验证。划分与旧 S11 不同，部分留出图曾用于旧实验训练或验证，不能宣称为全项目从未接触的盲测集。预检会记录留出图与旧 S11 各子集的重叠数。不要上传清单、权重或原始数据。

| 实验 | 优化器 | 初始学习率 |
| --- | --- | ---: |
| E1 | Adam | 1e-4 |
| E2 | Adam | 2e-4 |
| E3 | AdamW | 1e-4 |
| E4 | AdamW | 2e-4 |

E1 对齐论文的优化器和初始学习率。所有配置保持原项目的 ROI 与训练方法，输入 256×256，50 轮，无早停，batch 8，训练种子 292，强增强，AMP，缓存，三视图 TTA，BCE + soft Dice，四级深监督 8/4/2/1，梯度裁剪 1.0，余弦调度下限 1e-6。两种优化器的 weight_decay 系数均为 1e-4，Adam 使用耦合 L2，AdamW 使用解耦权重衰减。论文采用 224 输入、交叉熵和早停，解读时应注明这些差异。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_mihi -v
python run_mihi.py --datasets drishti rim refuge --dry-run
python -u run_mihi.py --datasets drishti rim refuge --parallel auto --max-parallel 4
```

默认三库共 56 组，每组设置 14 次训练。按 E1 到 E4 执行。可用 `--experiments e1 e2` 仅跑 Adam，再按原命令补全。预检在 `runs/plan_b/mihi_optimizer/splits/` 固定清单。建议预留 40 GiB。自动并发由 GPU 实测吞吐与可用显存决定，单卡显存不足时降低并发。使用相同命令可续跑，已完成且配置与清单一致的任务复用。并发队列复用现有基础设施，单任务的 `nas_score.json` 仅是验证结果缓存。此次没有结构搜索。仅按验证 mean Dice 选模，重新推理核验最佳权重。每组完成后生成对应 CSV，最终在 `reports/` 下写入逐次 `runs.csv`、汇总 `summary.csv` 和配对差值 `contrasts.csv`。先对 REFUGE 五次结果取平均，再对数据集等权平均。差值为原始指标之差，Dice/IoU 乘 100 即百分点。

另两库可单独准备和预检。ORIGA 复用 Six4475。GAMMA 使用 [公开镜像](https://www.kaggle.com/datasets/nebuplacid/gamma-challenge-dataset) 的 v2 归档，遵守数据许可。脚本用 curl 范围请求获取约 76 MB，校验三个区段的 SHA-256，在支持稀疏文件的 WSL Linux 文件系统临时重建所需 ZIP 区段，转换并验证全部 100 对 ROI。也可用 `--archive 本地原始ZIP路径`。单独放在 `datasets/MiHiGamma`，不会写入 Six4475。GAMMA 缺失不影响前三库。

```bash
python prepare_mihi_gamma.py
python run_mihi.py --datasets origa gamma --dry-run
```

### V2 进化式架构搜索（WSL / Linux）

在 `fundus` 环境中使用已有的 Optuna 4.x（建议 4.5 以上，测试版本为 4.9.0）。沿用上一轮的 `runs/plan_b/six4475/optuna_v2/search01/controls.json`。若缓存位于其他目录，预检和正式运行时均指定 `--controls 路径`。脚本核对六库 D0 配置、48 组 D7/V2 的 run.json、history.json、验证样本数及最佳轮次 Dice。IoU 取自已复核的缓存，无需恢复已删除的历史权重。请为新权重、日志和写入临时文件预留约 80 GiB。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_six_d7_v2 test_abc_search test_abc_nas -v
python run_abc_nas.py --dry-run
python -u run_abc_nas.py --parallel auto --max-parallel 4
```

固定原始 MiT-B2 ImageNet 初始化、3A + 3B + 1C 位置、D7 解码器和四级监督 8/4/2/1。每个候选独立初始化，三层 A 共用拓扑且各有自己的权重，B 同理。搜索仅改变以下结构。

| 模块 | 可演化的操作与连接 |
| --- | --- |
| A 跳连 | FFT 径向分带及门控方向，单路、串联或并联空间卷积，相加、拼接或门控，恒等、缩放或无残差 |
| B 上采样 | 局部注意力、亚像素重排或偏移采样，单路或双路，原始特征或跳连特征在采样前后引导，融合和卷积细化 |
| C 瓶颈 | 2–4 路局部卷积、条带卷积、空洞卷积、池化或全局注意力，平行、级联、稠密或分通道连接，空间、分组或逐通道权重及残差 |

使用 Optuna 的 NSGA-II，每代 8 个新架构，共 4 代。首代随机采样，后续按非支配排序和拥挤度选父代，交叉概率 0.9，每个基因突变概率 0.13。重复或非法提案在训练前重新采样，提案编号可跳号。每代开始前校验参数量（上限 32M）、四级输出和梯度。首次 dry-run 仅生成首代，后续结构取决于实际得分。

- 32 个候选各自在 G1020、ORIGA、RIM 和 Drishti 上训练完整 50 轮。按四库验证集排名选前 3 个，补跑 REFUGE 与 Chákṣu，合计 134 组。每组固定 split_seed=1337、seed=292、256×256、batch 8、强增强、AMP、AdamW 和原余弦计划。关闭早停和剪枝。选择最佳验证 mean Dice 的同一检查点，用原三视图 TTA 复算四项指标，测试集只参与划分清单核对。
- 进化的四目标为各库等权的 OC Dice、OC IoU、OD Dice、OD IoU。入围与最终排序使用原搜索的平衡分。相对对应库 V2 ABC，先算视杯两项平均增量 u、视盘两项平均增量 v（百分点），再算 `((u+v)/2 + min(u,v))/2`，同分按架构哈希排序。严格四项第一的库数另报，平局单列。六库验证均参与选择，结果属于探索性比较。历史 48 组只能作为参照，入选架构的组件贡献需另做配套消融。
- 自动模式用合成输入同步测量 1 到最多 4 个进程的 AMP 前反向总吞吐和显存，在留有显存余量的方案中，选达到实测峰值 95% 的最小并发数。实际训练还受 CPU、缓存和磁盘影响。每进程独立加载数据，缓存预读 workers=0。显存溢出后降低并行度并重试，单进程仍溢出则停止。可手动指定 `--parallel 1` 至 `--parallel 4`。
- 默认输出到 `runs/plan_b/six4475/nas_v2/search01/`。保留相同代码、依赖、缓存和数据，用原命令续跑。文件锁防止同目录多次启动，已完成的评分经核验后复用，部分训练从 last.pt 恢复。新搜索请更换 `--dest`。不要在运行中移动权重或修改配置。
- `generation_*.json` 存各代父代池和候选结构，`parallel.json` 记录自动测速，`screen_runs.csv` 和 `screen.csv` 记录四库结果及 Pareto 标记。每个入围架构子目录含 `runs.csv`、`four_metrics.csv`、`vs_best.csv`、`wins.csv`。`finalists.csv` 和 `winner.json` 汇总六库排名和优胜结构。权重、逐组训练日志在 `models/<架构哈希>/<数据集>/`。

### D7 V2 的 Optuna 自动搜索（WSL / Linux）

在已有 Six4475 数据、六库原始 D0 配置和 D7/V2 共 48 组完整训练目录的环境运行。每个历史目录需要原始 run.json、history.json 和 best.pt。只使用单库训练、验证分区，核对原始划分清单和指纹，测试分区不参与预测或选模。

```bash
python -m pip install 'optuna>=4.5,<5'
python -m unittest test_d7 test_d7_abc_v2 test_six_d7_v2 test_abc_search -v
python run_abc_search.py --dry-run
python -u run_abc_search.py --audit-only
python -u run_abc_search.py --parallel 2
```

- 默认写入 `runs/plan_b/six4475/optuna_v2/search01/`，原始结果只读。新实验用全新的 `--dest`，各步骤使用相同目录和预算。原命令可继续未完成的队列。单机单协调进程使用文件锁、SQLite 和独立的候选目录。默认串行，`--parallel 2` 在同一 GPU 同时跑两个数据集，显存不足时改回 1。按默认 30 个候选预留约 35 GiB 空间。恢复时复用已完成的试验，重启后 TPE 后续抽样顺序可能变化。
- `--dry-run` 在第 10、15、20、25、30、35、40 轮分别回放截至该轮的最佳 mean Dice 选模，记录八种消融在各库、两库和六库的 Spearman 排名相关、最终冠军在早期的名次、选错冠军的损失（百分点），见 curves.csv。每个库的 OC/OD 来自同一个检查点。历史逐轮仅有 Dice。
- `--audit-only` 在 CUDA 复核 48 个最佳检查点，按原验证集 TTA、有效标签逐图复算 IoU，并核对 Dice，写出 controls.csv、reliability.csv、decision.json 后停止。正式运行也会自动执行这些检查，复用同一实验的 controls.json。reliability.csv 的 four 行检验早期双 Dice 平衡分对完整训练四指标平衡分的预测能力。
- 预设筛选规则为 G1020 和 ORIGA 等权平均的早期平衡分对完整双 Dice、完整四指标平衡分的排名相关均至少 0.70，两位最终冠军在早期均排前二。同期两库 OC Dice、OD Dice、mean Dice 各自的排名相关均至少 0.50，且至少四个单库的平衡分相关达到 0.50。并列按最差名次处理。取最早满足条件的轮数。八种历史消融只提供探索性校准，不能保证新搜索空间中不漏掉好配置。
- 通过时默认 `--trials 30` 个不同配置在 G1020、ORIGA 使用上述轮数初筛，全程按 50 轮余弦学习率和原始初始化训练，前五从 last.pt 恢复到 50 轮。如果没有合格轮数，则默认改为 `--full-trials 10` 个配置在两库完整跑 50 轮，复用前五结果。两种路径都只让排名前二的配置补齐另四库。两个预算可在新实验开始前调整，最小均为 5。
- `abc_search_space.py` 中列出 13 个离散参数。A 搜索跳连层级、频率切分、输入残差系数和跨频段或同频段门控。B 搜索 3×3 或 5×5 窗口、原始或经过 A 的 Query、注意力与双线性路径的融合比例。C 搜索局部卷积核、通道宽度、尺度分组和池化网格。另搜索 OC 相对 OD 的损失权重和四级监督权重。其余固定为 seed 292、split_seed 1337、batch 8、256×256、原始增强和验证协议。配置保存在检查点 plan.abc_search，按 model_from_plan 重建。各候选独立训练。
- Optuna 多目标 TPE 最大化等权宏平均 OC Dice、OC IoU、OD Dice、OD IoU，screen.csv 标明 Pareto 前沿。每个阶段均相对相同预算的原始 V2 ABC 计算增量。先分别计算杯和盘的平均增量（百分点），两者均值与较小值各占平衡分的一半。短周期晋级只用经回放检验的两项 Dice，完整训练与最终选择均用四项。平分时优先较早试验。full_screen.csv、six.csv 和对应的 *_runs.csv 记录排名和逐库结果。best.json 是搜索到的最高分候选，分数非正时不建议替换 V2。trial_*_four_metrics.csv、*_vs_best.csv、*_wins.csv 分别给出各候选与历史 48 组的对照、差值、独占和并列第一统计。两名候选都报告，按六库平衡分选择，不按获胜库数事后切换。
- 这六个库的验证集都参与了开发。改变损失或监督权重后，历史对照只能用于筛选。需要正式消融时，保持同一命令追加 `--confirm`，锁定胜出配置的训练策略，在六库对 none/A/B/C/AB/AC/BC/ABC 采用 292、293、294 三个配对种子，输出 matched_ablation.csv 和 matched_seed_means.csv。该阶段涉及 144 组结果，复用已完成的胜出 ABC，默认不启动。测试集仍保留。

### D7 V9 六库 ABC 初筛

V9 从 V2 出发，保留 MiT-B2、三个 ASIM、三个局部注意力上采样模块、AMSP、两层共享 D1 卷积以及四级深监督（8/4/2/1）。令 X 为共享 D1 输出，新增的视杯分支依次执行 3×3 深度卷积、8 组 GroupNorm、SiLU 和零初始化的 1×1 卷积，输出残差 R。S1 沿用原始两行权重，分组读取 OC 的 X+R 和 OD 的 X。初始 R 为零，S2–S4 不变。OD 损失不会更新视杯分支，但两项损失仍会更新共享层。V9 ABC 共 27,233,708 个参数，比 V2 ABC 多 4,800 个。

在已有 V2 全消融和 V8 ABC 六库结果的仓库根目录运行，首次预检应为 54 组 reuse、6 组 new。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_d7_abc_v3 test_d7_abc_v4 test_six_d7_v2 test_d7_abc_v5 test_d7_abc_v6 test_d7_abc_v7 test_d7_abc_v8 test_d7_abc_v9 -v
python run_six_d7_v9.py --dry-run
python -u run_six_d7_v9.py
```

- 保留六库 D0 的 run.json 和 54 组对照的原始配置、历史及 best.pt。每库只读复核 D7、V2 A/B/C/AB/AC/BC/ABC 和 V8 ABC，缺失或协议不符时停止。只训练 V9 ABC，沿用 ImageNet 初始化、50 轮、batch 8、256×256、seed 292、split_seed 1337。按验证 mean Dice 选择每组的单个最佳检查点，所有指标均用同一检查点复算。仅验证集，不评估测试集。
- 权重保存在 `runs/plan_b/six4475/anatodino_b/backbones/d7_abc_v9/v2_d1_cup_residual_v1/abc/`。中断后重新执行原命令可复用完整记录、恢复有效断点。全部完成后可加 `--report-only` 仅复算报告。
- 报告位于 `runs/plan_b/six4475/d7_abc_v9_six/split1337-seed292/<时间戳>/`。runs.csv 有 60 组记录，four_metrics.csv 列出每库十组及等权宏平均的 OC Dice、OC IoU、OD Dice、OD IoU。vs_best.csv 以全部九个对照为参照给出排名、历史最佳与对应模型，以及相对最佳、D7、V2 ABC、V8 ABC 的百分点差值（含 vs_v8_abc_pp）。wins.csv 分开统计四项独占第一与含并列第一，按未舍入数值比较，容差 1e−12。宏平均不计入库数。
- 这轮只比较不同版本。单独使用 `plan_b.py --model anatodino_b --backbone d7_abc_v9` 时，所有 `--modules` 组合均保留 OC 残差分支，包括 `none`。

### D7 V8 六库 ABC 初筛

V8 复用 V2 的 MiT-B2、三个 ASIM、三个局部注意力上采样模块、AMSP 和四级深监督（8/4/2/1）。仅拆分最细层 D1 的第二个卷积块。第一块仍共享，第二块由两个独立的 64 通道 3×3 卷积、GroupNorm 和 SiLU 分支组成。S1 用两组 1×1 卷积，第一组只读 OC 特征，第二组只读 OD 特征。S2–S4 不变。两分支复制相同种子下 V2 第二块的初始参数，保留原有 S1 两行权重，不加载已训练的 V2 最佳权重。V8 ABC 共 27,265,900 个参数，比 V2 ABC 多 36,992 个。

在已有 V2 六库消融结果的仓库根目录运行。首次预检须确认 48 组 reuse、6 组 new。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_d7_abc_v3 test_d7_abc_v4 test_six_d7_v2 test_d7_abc_v5 test_d7_abc_v6 test_d7_abc_v7 test_d7_abc_v8 -v
python run_six_d7_v8.py --dry-run
python -u run_six_d7_v8.py
```

- 保留六库 D0 的 run.json 以及 D7、V2 A/B/C/AB/AC/BC/ABC 的配置、历史与 best.pt。脚本只读复核这 48 组，历史缺失或协议不一致时停止。每库仅训练 V8 ABC，沿用 50 轮、batch 8、256×256、seed 292 和 split_seed 1337。每组按验证 mean Dice 选择一个检查点，复算四项验证指标，不评估测试集。
- 权重保存在 `runs/plan_b/six4475/anatodino_b/backbones/d7_abc_v8/v2_d1_split_conv2_v1/abc/`。中断后重跑原命令可复用完整记录、恢复有效断点。全部完成后可用 `--report-only` 仅复算报告。
- 报告位于 `runs/plan_b/six4475/d7_abc_v8_six/split1337-seed292/<时间戳>/`。four_metrics.csv 列出每库九组和六库等权宏平均的 OC Dice、OC IoU、OD Dice、OD IoU。vs_best.csv 给出各项排名及相对历史最佳、D7、V2 ABC 的百分点差值。wins.csv 分开统计四项独占第一与含并列第一，按未舍入指标比较，容差 1e−12。宏平均不计入达标库数。
- 这轮 V8 ABC 与 V2 ABC 的差异是 D1 拆分及相应参数增量。若后续做同架构消融，`plan_b.py --model anatodino_b --backbone d7_abc_v8` 下各 `--modules` 组合均保留拆分后的 D1，包括 `none`。这些额外组合不会在初筛中启动。

### D7 V7 六库 ABC 初筛

V7 只更改 V2 瓶颈 C 的多尺度融合。A 仍为带外层残差的 ASIM，B 仍以 A 的输出生成 Query，沿用局部注意力上采样、通道拼接和双卷积。C 将 512 通道压缩至 128 通道，保留局部深度卷积和 4×4、2×2、1×1 三条池化路径。四路特征对齐后拼接，在每个位置预测 8 组各 4 个分数。每组仅沿尺度轴做 Softmax，用得到的四个权重融合该组连续的 16 个通道，再按原通道顺序合并、升维并与输入相加。用 V2 同种子初始尺度头的参数复制初始化各组，训练时各组独立学习。V7 ABC 共 27,232,520 个参数，比 V2 ABC 多 3,612 个。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_d7_abc_v3 test_d7_abc_v4 test_six_d7_v2 test_d7_abc_v5 test_d7_abc_v6 test_d7_abc_v7 -v
python run_six_d7_v7.py --dry-run
python -u run_six_d7_v7.py
```

- 在已完成 V2 六库消融的仓库根目录运行。保留各库 D0 的 run.json 以及 D7、V2 A/B/C/AB/AC/BC/ABC 的配置、历史与 best.pt。首次应有 48 组 reuse、6 组 new。缺少历史对照或协议不匹配时停止，不补训对照。新训仅限每库 V7 ABC，沿用 DS4（8/4/2/1）、50 轮、batch 8、256×256、seed 292 和 split_seed 1337。按验证 mean Dice 选单个最佳检查点，四项指标均基于同一检查点复算，不评估测试集。
- 权重保存在 `runs/plan_b/six4475/anatodino_b/backbones/d7_abc_v7/asim_up_grouped_amsp_g8_v1/abc/`。中断后重跑原命令可复用完整记录、恢复有效断点。全部完成后可加 `--report-only` 只复算报告。
- 报告位于 `runs/plan_b/six4475/d7_abc_v7_six/split1337-seed292/<时间戳>/`。four_metrics.csv 给出每库九组和六库等权宏平均的 OC Dice、OC IoU、OD Dice、OD IoU。vs_best.csv 给出排名及相对历史最佳、D7 和 V2 ABC 的百分点差值。wins.csv 将四项独占第一和含并列第一分开统计，使用未舍入指标和 1e−12 容差，宏平均不计入库数。
- 这轮只比较 V7 ABC 与历史对照。后续同版消融仍需用 `plan_b.py` 的 `--model anatodino_b --backbone d7_abc_v7` 分别指定 `--modules c`、`--modules ac` 和 `--modules bc` 补训。A、B、AB 复用 V2，none 复用 D7。

### D7 V6 六库 ABC 初筛

基于 V2 保留三层 A（带外层残差的 ASIM）和瓶颈 C（AMSP）。B 的三个上采样层都用原始 MiT 特征 Fi 生成 Query，深一级解码特征提供 3×3 邻域的 Key 和 Value。频域跳连 Y 和局部注意力上采样 U 并行计算。将两路特征拼接后，通过 1×1 卷积降至 16 通道、GELU、1×1 卷积和两路 Softmax，得到每个位置的两个权重。权重乘 2 后分别调制 Y 和 U，按原通道顺序拼接后进入 D7 双卷积。末层零初始化使两路初始增益均为 1，保留原有拼接尺度。Query 的来源已改变，因此完整模型初始输出可以不同于 V2。V6 ABC 共 27,244,418 个参数。

在已完成 V2 六库消融的仓库根目录运行以下命令。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_d7_abc_v3 test_d7_abc_v4 test_six_d7_v2 test_d7_abc_v5 test_d7_abc_v6 -v
python run_six_d7_v6.py --dry-run
python -u run_six_d7_v6.py
```

- 首次应为 48 组 reuse 和 6 组 new。保留六库 D0 的 run.json 及 D7、V2 A/B/C/AB/AC/BC/ABC 的配置、历史与 best.pt。脚本只读复核上述 48 组，缺失或协议不符时停止。每库仅训练 V6 ABC，沿用 DS4（8/4/2/1）、50 轮、batch 8、256×256、seed 292、split_seed 1337。按验证 mean Dice 选择单个检查点，复算四项验证指标，不评估测试集。
- 权重写入 `runs/plan_b/six4475/anatodino_b/backbones/d7_abc_v6/asim_raw_query_fusion_amsp_v1/abc/`。重复运行复用完整记录并恢复有效断点。全部完成后可用 `--report-only` 只复算报告。
- 报告位于 `runs/plan_b/six4475/d7_abc_v6_six/split1337-seed292/<时间戳>/`。除 runs.csv 和 comparison.csv 外，four_metrics.csv 列出六库和等权宏平均的九组 OC Dice、OC IoU、OD Dice、OD IoU。vs_best.csv 给出各项排名及相对历史最佳、D7、V2 ABC 的百分点差值。wins.csv 分开统计四项独占第一与含并列第一，按未舍入指标比较，容差 1e−12。宏平均不计入达标库数。
- 本次为跨版本筛选，历史 B/AB/BC 仍使用 V2。以后做同版完整消融时可用 `plan_b.py` 的 `--model anatodino_b --backbone d7_abc_v6 --modules b|ab|bc|abc` 选择其中一种组合。无 B 的 A、C、AC 复用 V2，none 对应原始 D7。

### D7 V5 六库 ABC 初筛

仅改变 V2 的 A。三条跳连各自从原始特征 X 计算 G = 2 × sigmoid(Conv1×1(GELU(DWConv3×3(X))))，每个空间位置共享一个跨通道的增益。末层权重和偏置初始化为零，令 G = 1。输出 X + G × F_freq(X) 保留 V2 频域支路和外层残差，同时供解码器拼接和 V2 局部上采样的 Query 使用。B 和 C 的实现与初始化沿用 V2。V5 ABC 共 27,234,543 个参数。

在已完成六库 V2 完整消融的环境中执行以下命令。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_d7_abc_v3 test_d7_abc_v4 test_six_d7_v2 test_d7_abc_v5 -v
python run_six_d7_v5.py --dry-run
python -u run_six_d7_v5.py
```

首次预期 48 组 reuse、6 组 new。必须保留六库 D0 的 run.json 及 D7 和 V2 的全部历史记录和 best.pt。脚本只读复核每库 D7、V2 A/B/C/AB/AC/BC/ABC。缺失或不匹配的历史对照会阻止训练。每库仅新增 V5 ABC，参数沿用 DS4、50 轮、batch 8、256×256、训练种子 292、划分种子 1337。按原始验证 mean Dice 选择单个最佳检查点，统一复算验证指标，不评估测试集。中断后重复相同命令可复用完整记录并按原框架恢复有效断点，全部完成后可用 `--report-only` 只生成报告。

权重位于 `runs/plan_b/six4475/anatodino_b/backbones/d7_abc_v5/asim_spatial_gain_amsp_v1/abc/` 下。汇总保存至 `runs/plan_b/six4475/d7_abc_v5_six/split1337-seed292/<时间戳>/`。

- `runs.csv` 保存 54 组运行记录，`comparison.csv` 沿用相对 D7 的完整指标。
- `four_metrics.csv` 列出九个模型在各库和六库等权宏平均的 OC Dice、OC IoU、OD Dice、OD IoU，数值范围 0–1。
- `vs_best.csv` 对每个指标列出 V5 排名、历史最佳模型及相对历史最佳、D7、V2 ABC 的百分点差值。宏平均先逐模型求六库均值再排名。
- `wins.csv` 分开统计四项独占第一与含并列第一的达标情况。按原始精度比较，绝对差不超过 1e−12 视为并列，六库宏平均单列。历史 A、AB、AC、ABC 仍是 V2，此表仅用于跨版本筛选。

### D7 V2 六库完整消融

每库在固定单次划分上独立运行 D7、A、B、C、AB、AC、BC、ABC。使用 V2 原始 ASIM、局部注意力上采样、AMSP，沿用四级深监督、50 轮、batch 8、256×256、训练种子 292、划分种子 1337。需要六库 D0 的 run.json，以及 G1020、ORIGA 共 16 组已完成的 D7 和 V2 消融记录与最佳权重。历史两库只读。核验协议与清单后依次补齐 RIM、Drishti、REFUGE、Chákṣu 的 32 组，按验证 mean Dice 选模，不评估测试集。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_six_d7_v2 -v
python run_six_d7_v2.py --dry-run
python -u run_six_d7_v2.py
```

首次预期 16 组 reuse、32 组 new。中断后重新运行相同命令，程序会复用已完成的组，并对有有效断点的未完成组调用原训练框架续训。全部完成后可用 `--report-only` 重新汇总。各实验权重沿用 D7 和 V2 的路径。汇总目录为 `runs/plan_b/six4475/d7_abc_v2_six/split1337-seed292/<时间戳>/`。

- `runs.csv` 每复核一组即更新，含逐组时间、显存、最佳轮及有效标注数。
- `ablation.csv` 含各库完整八行和宏平均，分别报告原两库、追加四库及全部六库。各库等权，OC 和 OD 仅统计各自标签有效的图像。
- `comparison.csv` 报告各组合减 D7。`marginal.csv` 报告 ABC 减 BC、AC、AB。两表中的 macro 均为六库等权平均。Dice 和 IoU 差值以百分点计，边界距离以 256 网格像素计。

### D7 ABC v4 · 用原始编码器特征生成 Query

在三个解码层分别将原始 MiT 特征 Fi 送入两条路径。V3 的 A 生成无外层残差的频域跳连，V2 的 B 直接用 Fi 投影出 Query，仍从深层解码特征生成 Key 和 Value，执行 3×3 局部注意力上采样。两路结果按通道拼接后进入原 D7 双卷积。B 不使用 V3 的双线性融合门控。AB 使用原 D7 瓶颈，ABC 使用 V2 的 AMSP。保留四级深监督（8/4/2/1）、原始训练协议和分结构缺标屏蔽。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_d7_abc_v3 test_d7_abc_v4 -v
python run_d7_abc_v4.py --dry-run
python -u run_d7_abc_v4.py
```

默认只运行 G1020 和 ORIGA，每库复用 D7、V3 A、V2 B、V2 C、V2 AB/ABC、V3 AB/ABC，首次共 16 组 reuse、4 组 new。历史对照缺失或协议不符时停止，绝不自动补训对照。新训练仅包含 V4 AB（31,700,840 参数）和 ABC（27,228,908 参数），分别写入 `runs/plan_b/six4475/anatodino_b/backbones/d7_abc_v4/asim_no_residual_raw_query_amsp_v1/{ab,abc}/`。仅验证，使用 `--report-only` 可在所有实验完成后重新汇总。

汇总目录为 `runs/plan_b/six4475/d7_abc_v4/split1337-seed292/<时间戳>/`。

- `runs.csv` 记录各组验证指标。`comparison.csv` 以原始 D7 为对照，分别给出单库和等权宏平均结果。
- `contrasts.csv` 以 model 减 reference 计算差值。比较 V4 与 V2/V3 同组合、V4 AB 与 V3 A 或 V2 B，以及 V4 ABC 与 V4 AB。Dice 和 IoU 差值单位为百分点，ASSD 和 HD95 为 256 网格像素。
- ABC 与 AB 可观察加入 C 的效果。跨版本比较还涉及 A 的残差或 B 的门控变化，不能单独归因于 Query 来源。

### D7 ABC v3 · 去掉 A 外层残差，门控融合两种上采样

- A 在 F1–F3 跳连上直接输出 ASIM 频域处理及投影结果，不再加回输入。内部频带交互与 V2 相同。
- B 在三个解码层分别计算原始 D7 双线性路径和 V2 局部注意力路径。两路共用投影，拼接后经 1×1 卷积和 sigmoid 得到逐位置、跨通道共享的自适应权重 g，输出为 (1−g) × 双线性结果 + g × 注意力结果。各层独立学习，g 初始为 0.10。三个门共增加 899 个参数。
- C 直接沿用 V2 的 AMSP。完整 ABC 有 27,229,807 个参数。四级监督、数据划分、训练与验证协议沿用 D7。

在已经完成 V2 消融的工作区运行以下命令。

```bash
python -m unittest test_d7 test_d7_abc_v2 test_d7_abc_v3 -v
python run_d7_abc_v3.py --dry-run
python -u run_d7_abc_v3.py
```

默认仅跑 G1020 和 ORIGA，首次应复用 12 组（每库 D7 和 V2 的 A、B、AB、ABC、C），新训 8 组（每库 V3 的 A、B、AB、ABC）。历史对照缺失或核验失败时停止，不补训历史模型。可用 `--variants a b ab abc ac bc` 扩展，或用 `--report-only` 复核已完成的实验。仅评估验证集。

汇总目录为 `runs/plan_b/six4475/d7_abc_v3/split1337-seed292/<时间戳>/`。`runs.csv` 记录各组指标，`comparison.csv` 对比原始 D7，`vs_v2.csv` 对比同组合 V2。OC、OD 分别按有效标注逐图计算 Dice 和 IoU，差值以百分点报告。用 A 与 A、B 与 B 的跨版本差值分别检验单项改动，AB 和 ABC 的跨版本对照同时改变了两项。

### D7 ABC v2 · 3 条频域跳连、3 次自适应上采样、1 个多尺度瓶颈

使用原始 D7 DS4 作为同库对照。保留 ImageNet MiT-B2、D3–D1 的拼接与双卷积，以及 S1–S4 四个杯盘预测头。训练时各头插值到 256×256，按 8/4/2/1 加权平均缺标屏蔽的 BCE + Dice。推理仍只用 S1，三视图 TTA、OC×OD、阈值 0.5。关闭旧版 BODConv、CSDA、AS-SSM、几何辅助损失和 ASHS。

| 开关 | 位置和计算 | 关闭时 |
| --- | --- | --- |
| A · ASIM ×3 | 仅处理 F1–F3 跳连，1×1 降至四分之一通道。FP32 实数 FFT，按半径以 0.25 周期/格为中心、0.05 为过渡参数做互补软分频。两带分别从对数幅度学习非负增益，再以对方的门控加权。保留原相位，逆 FFT、1×1 投影并加回输入 | 原始跳连 |
| B · 自适应上采样 ×3 | D4→D3、D3→D2、D2→D1。当前跳连生成 Q，深层特征生成 K，原 D7 的 1×1 投影生成 V。每个细网格位置对父格周围 3×3 邻域做 32 维缩放点积注意力，复制填充，重组 V 后与该跳连拼接 | 双线性上采样后投影 |
| C · AMSP ×1 | F4→D4，替换原瓶颈双卷积。降至 128 通道，局部 3×3 深度卷积与 4²、2²、1² 池化投影并行。对齐至 8² 后拼接，逐位置 softmax 加权四条路径，投影并加回 F4 | 原始瓶颈双卷积 |

各层独立参数，同种子下各组合的共享权重初始化一致。启用 C 同时改变了瓶颈结构和参数量，解读消融时应同时比较容量。完整 ABC 为 27,228,908 个参数，原始 D7 为 31,563,016 个。

在已有 Six4475、D0 协议记录和两库原始 D7 DS4 的 run.json、history.json、best.pt 就位后运行

```bash
python -m unittest test_d7 test_d7_abc test_d7_ds test_d7_ashs test_d7_abc_v2 -v
python run_d7_abc_v2.py --dry-run
python -u run_d7_abc_v2.py
```

- 默认 G1020（714/153/153）、ORIGA（455/97/98），每库复用一个历史 D7，对 A、B、C、ABC 分别从同源 ImageNet 权重独立训练。首次预检应为 2 组 reuse 和 8 组 new。固定 50 轮、256×256、batch 8、seed 292、split_seed 1337。仅按验证 mean Dice 选模和复算，不评估测试集。对照缺失或协议不符时停止。
- 单独运行可加 `--datasets g1020 --variants a`，补两两组合用 `--variants ab ac bc`。全部完成后用 `--variants a b c ab ac bc abc --report-only` 仅汇总。重跑同一队列复用已完成的匹配记录，按原框架从有效断点续训。单组 Plan B 对应 `--model anatodino_b --backbone d7_abc_v2 --modules abc`，指定 `--modules none` 回到原 D7。旧版入口 `run_d7_abc.py` 保留。
- 新变体写入 `runs/plan_b/six4475/anatodino_b/backbones/d7_abc_v2/asim_up_amsp_v1/<组合>/`。验证汇总和逐组日志在 `runs/plan_b/six4475/d7_abc_v2/split1337-seed292/<时间戳>/`。runs.csv 记录单次指标、参数、耗时与显存，comparison.csv 给出单库与等权宏平均的 d7_v2_<组合> 减 d7，Dice 差为百分点，ASSD、HD95 为 256 网格像素，vCDR MAE 为比值。

### D7 ASHS 分层监督消融（G1020、ORIGA）

沿用原始 D7 的 MiT-B2、U 形解码器、四个预测头和 8/4/2/1 归一化损失权重。ABC 关闭，推理仍只用 S1，三视图 TTA、OC×OD 和 0.5 阈值保持不变。ASHS 不增加参数。使用原 Six4475、同一输出根目录中的 MiT-B2 记录和完整 D7 DS4 对照。

```bash
python -m unittest test_d7 test_d7_ds test_d7_abc test_d7_ashs -v
python run_d7_ashs.py --dry-run
python -u run_d7_ashs.py
```

默认首次队列应复用两组 DS4，新增 10 组。各组独立从 ImageNet 初始化，训练 50 轮，batch 8，256×256，seed 292，split_seed 1337。缺少完整 DS4 时停止。已完成的变体通过核验后复用，中断的实验按原 Plan B 断点规则恢复。仅按验证 mean Dice 选模、复算，不评估测试集。

| 组别 | S2–S4 训练目标 | CSV 名称 |
|---|---|---|
| E0 | 原 DS4 上采样预测与原始二值标注，仅读取历史记录 | d7 |
| E1 | 原生网格区域占比 Q | d7_e1 |
| E2 | 0.5 Q + 0.5 G | d7_e2 |
| E3 | 解剖尺度门控，α = sigmoid((r − 2) / 0.75) | d7_e3 |
| E4 | 加入网格集中程度，α = sigmoid((r R − 2) / 0.75) | d7_e4 |
| E5 | E4 加杯盘嵌套校正 | d7_e5 |

- S1 始终使用原二值目标和 BCE + Dice。E1–E5 在增强后的同一标注上生成 32²、16²、8² 的原生目标，辅助损失统一用 BCE + 分母为 Σp² + Σt² 的 Dice。E1 与 E0 同时改变了网格和损失形式，不能单独归因于软标签。
- Q 是逐图逐结构平均池化结果。等效直径 r = 2√(ΣQ/π)，单位为网格。R = ΣQ² / max(ΣQ, 1e−8) 是前景集中程度的代理量。G 用原标注质心和横纵标准差构造二维高斯，标准差下限 0.5 格，校准至与 Q 等面积，峰值不超过 1。空目标保持零。E3–E5 先生成 αQ + (1−α)G。上述常数为预设初值，未根据验证结果调优。
- E5 仅在两结构均有标注时固定 OD，将超出 OD 的 OC 质量按剩余盘内空间比例重新分配，在嵌套标注下保持杯面积。缺失的结构不计损失或门控统计。history.json 记录每轮各层各结构的平均 α，E4/E5 另记校正前越界质量占杯质量的比例 s2_oc_excess_fraction 等，分母为双有效且杯非空的图数。
- 独立运行可用 `python run_d7_ashs.py --datasets g1020 --variants e5`，自动带同库 E0。仅复核对照可用 `--variants e0`。用 `--report-only` 仅复算已完成的所选组。重复参数或无效配置会报错。
- 新权重写入 `runs/plan_b/six4475/anatodino_b/backbones/d7/ashs_v1/<e1…e5>/intra-<库>/split1337-seed292/`。汇总目录为 `runs/plan_b/six4475/d7_ashs/split1337-seed292/<时间戳>/`。runs.csv 含各组指标、耗时和显存。comparison.csv 比较各变体与 E0，incremental.csv 仅比较已选的相邻组。表中 macro 按所选库等权平均，Dice 差值用百分点，ASSD/HD95 用 256 网格像素，vCDR MAE 用比值。仅选 E0 时只生成 runs.csv。

### 原始 D7 深监督消融（G1020、ORIGA）

固定 MiT-B2、双卷积解码器、数据划分与完整参数初始化，关闭 ABC。每个实验保留四个预测头的参数，只执行参与损失的头。未启用的头没有梯度，主分割损失仍通过四级解码器反传。每个有效杯盘标签等权计算 BCE + soft Dice，屏蔽缺标。下表给出归一化前的相对权重，最终损失除以该行权重之和。

| 组别 | S1 | S2 | S3 | S4 | CSV 模型名 |
|---|---:|---:|---:|---:|---|
| DS1 | 8 | — | — | — | d7_ds1 |
| DS2 | 8 | 4 | — | — | d7_ds2 |
| DS3 | 8 | 4 | 2 | — | d7_ds3 |
| DS4 | 8 | 4 | 2 | 1 | d7（历史对照） |

在 Six4475、原始 MiT-B2 协议记录和两库 D7 的 run.json、history.json、best.pt 就位后执行

```bash
python -m unittest test_d7 test_d7_abc test_d7_ds -v
python run_d7_ds.py --dry-run
python -u run_d7_ds.py
```

- 首次预检应为 2 组 reuse 和 6 组 new。DS4 沿用原 D7 的路径和配置，缺少完整对照会停止。DS1–DS3 从相同 ImageNet 预训练源独立训练，50 轮、batch 8、256×256、seed 292、split_seed 1337。单库固定划分，按最佳验证 mean Dice 选模，推理只用 S1，保留三视图 TTA、OC×OD 和阈值 0.5。队列不评估测试集。
- 新训练写入 `runs/plan_b/six4475/anatodino_b/backbones/d7/deep_supervision/<ds1|ds2|ds3>/intra-<库>/split1337-seed292/`。重新执行会校验并复用已完成记录，支持从有效断点续训。单项训练可在原始 D7 的 plan_b.py 命令中加入 `--d7-ds ds1`、`ds2` 或 `ds3`。省略该选项与指定 `ds4` 等价。
- 查看 `runs/plan_b/six4475/d7_ds/split1337-seed292/<时间戳>/`。runs.csv 记录八组最佳及末轮指标、资源和有效标注数。comparison.csv 的 d7_ 前缀列为 DS4 对照，差值按各组减 DS4 计算，含单库和等权宏平均。Dice 用百分点，ASSD 和 HD95 用 256 网格像素，vCDR MAE 用比值。全部完成后可用 `python run_d7_ds.py --report-only` 仅复算验证结果。

### D7 · BODConv、CSDA、AS-SSM 独立消融

保留 MiT-B2 ImageNet 编码器和四级深监督，S1–S4 在 64、32、16、8 网格预测杯、盘，插值到 256 网格后按 8、4、2、1 加权求均值。推理只用 S1，沿用三视图 TTA、OC×OD 和 0.5 阈值。各层独立参数。每组从相同预训练源开始，各模块在不同组合下保持相同初始权重。D7 的 best.pt 仅用于复算对照验证指标。

| 开关 | 位置 | 实现 |
|---|---|---|
| a | F1、F2、F3 跳连 | BODConv 从单位法向场得到正交切向，沿两方向各采 5 点，深度卷积后拼接投影，残差回注 |
| b | D1、D2、D3 | CSDA 替换双卷积中的第二块。每头 8 通道，对逐点 QK 外积求 3×3 中心和 5×5 去中心外环均值，分别做通道 softmax，中心减去可学习系数乘外环后作用于 V，再投影并加残差 |
| c | F4 到 D4 | AS-SSM 从 F4 全局均值预测杯盘归一化宽高。两组各 64 通道，宽控水平、高控垂直，行列分别双向扫描，均值融合后投影并加残差。每轴以预测直径的一半作为基础记忆半衰距离，最小 0.5 格，相邻特征差异进一步加速衰减 |

A 额外使用 0.05 倍方向损失。取增强后有效掩膜的截断有符号距离场，平滑后计算外法向，在最近有效边界 4 像素带内求余弦损失并平均三个尺度，排除等距点和零梯度。C 额外使用 0.1 倍宽高 Smooth L1 损失（beta 0.05）。两项仅训练时使用，忽略缺标及增强后为空的结构，history.json 记录未加权辅助项。B 无辅助损失。这些系数为首轮设定。消融比较包括对应辅助损失，不单独归因于结构。

在原有 Six4475 环境、D0 协议记录和完整 D7 权重及日志就位后执行

```bash
python -m unittest test_d6 test_d7 test_d8 test_d9 test_d7_abc -v
python run_d7_abc.py --dry-run
python -u run_d7_abc.py
```

- 默认仅 G1020（714/153/153）、ORIGA（455/97/98）。首次 2 组 reuse、8 组 new，依次训练 A、B、C、ABC。50 轮、batch 8、256×256、seed 292、split_seed 1337，单次划分，只训练和验证。以最佳验证 mean Dice 选权重。重跑同一命令会校验并复用完整记录，按原框架恢复可续训的断点。
- 可选 `--variants ab ac bc` 补双模块，`--variants a b c ab ac bc abc --report-only` 在全部完成后汇总。可加 `--datasets g1020`。单项入口为 `python plan_b.py datasets/Six4475 --model anatodino_b --backbone d7_abc --modules abc --dataset g1020 --seed 292 --check-baseline`。将 `--modules` 设为 `none` 会回到原始 D7 配置和目录，已有对照请用队列复用。
- 模型保存在 `runs/plan_b/six4475/anatodino_b/backbones/d7_abc/bodconv_csda_asssm_v1/<组合>/intra-<库>/split1337-seed292/`。汇总与独立日志在 `runs/plan_b/six4475/d7_abc/split1337-seed292/<时间戳>/`。runs.csv 列出各次运行的参数量、资源和验证指标，comparison.csv 给出单库及等权宏平均的原 D7、变体和变体减 D7 的差值。Dice 用百分点，ASSD、HD95 用 256 网格像素，vCDR MAE 用比值。

### D9 · 半分辨率 RGB 跳连与 D6、D7、D8 对照

D9 沿用 D8 的 MiT-B2 和 U 型解码器。两条分支读取同一个增强、归一化后的 256×256 RGB 张量。新增 CNN 用两次 3×3 Conv、GroupNorm 和 SiLU（步长 2、1，通道 3→16→16）直接提取 128×128 特征。D1 双线性上采样到 128×128 后与它拼接，双卷积将 80 通道依次变为 32、32，最后由 S1 输出杯盘 logits。同种子下，D9 保留 D8 的共享初始权重，包括融合卷积原有的 64 个输入通道。D9 从 ImageNet MiT-B2 独立训练，不载入已训练的 D8 权重。共 31,598,136 个可训练参数，比 D8 增加 7,408 个。

S1–S4 仍位于 128、32、16、8 网格。训练时统一对齐到 256 网格，使用 8/4/2/1 权重及缺标屏蔽。推理只使用 S1。关闭 ABC 和 DINO，沿用 50 轮、batch 8、seed 292、split_seed 1337、AMP、缓存、强增强和三视图验证。

```bash
python -m unittest test_d6 test_d7 test_d8 test_d9 -v
python run_d9.py --dry-run
python -u run_d9.py
```

- 保留 D0 协议记录和 D6–D8 的历史记录及权重。首次预检应为 6 组 reuse、2 组 new。G1020 划分 714/153/153，ORIGA 划分 455/97/98。只训练 D9，任一对照缺失或协议不符即停止。不跑交叉验证或测试集。中断后可用同一命令从匹配的断点续训，仅重做汇总用 `python run_d9.py --report-only`。
- D9 权重保存在 `runs/plan_b/six4475/anatodino_b/backbones/d9/intra-<库>/split1337-seed292/`。验证汇总保存在 `runs/plan_b/six4475/paired_d6_d7_d8_d9/split1337-seed292/<时间戳>/`。
- `runs.csv` 记录 8 组结果，`comparison.csv` 给出单库与两库等权宏平均的 D9−D6、D9−D7、D9−D8。Dice 差为百分点，ASSD、HD95 差为 256 网格像素，vCDR MAE 差为比值。主比较 D9−D8 评估 RGB 分支与拼接卷积的联合影响，再对照 D6 的视杯和 D7 的视盘表现。

### D8 · 128×128 主监督与 D6、D7 对照

D8 复用 D7 的 MiT-B2、三条原始跳连和 U 型解码器。在 256×256 输入下，将 64×64×64 的 D1 双线性上采样至 128×128，接两次 3×3 Conv、GroupNorm 和 SiLU（64→32→32 通道），再用 1×1 卷积预测杯盘。S1 移到新增层，S2/S3/S4 保持在 32/16/8 网格。训练时四路 logits 均对齐至 256×256 后按 8/4/2/1 计算缺标屏蔽损失，推理只用 S1。无第五个预测头、ABC 或 DINO。D8 共 31,590,728 个参数，比 D7 增加 27,712 个。

在原有 Six4475 环境中运行，保留 D0 的协议记录及 D6、D7 的历史权重和日志。

```bash
python -m unittest test_d6 test_d7 test_d8 -v
python run_d8.py --dry-run
python -u run_d8.py
```

- 首次预检应为 4 组 reuse、2 组 new。仅 G1020 和 ORIGA 的 D8 从 MiT-B2 ImageNet 权重独立训练。沿用原 D7 的 50 轮、batch 8、256×256、训练种子 292、划分种子 1337、AMP、强增强、缓存和三视图验证。历史 D6 或 D7 缺失或协议不符时停止。重跑只会续训匹配且具备断点的 D8 或复用完成记录。
- 权重与历史保存在 `runs/plan_b/six4475/anatodino_b/backbones/d8/intra-<库>/split1337-seed292/`。汇总写入 `runs/plan_b/six4475/paired_d6_d7_d8/split1337-seed292/<时间戳>/`。仅复算已完成结果用 `python run_d8.py --report-only`。
- 使用各组验证 mean Dice 最佳权重复算验证指标。仅训练和验证，不评估测试集。`runs.csv` 列出六组结果，`comparison.csv` 列出每库与等权宏平均，分别计算 D8−D7 和 D8−D6。Dice 差为百分点，ASSD 和 HD95 差为 256 网格像素，vCDR MAE 差为比值。以 D8−D7 判断新增解码层与主监督位置调整的联合效果。输入分辨率固定，未引入更高分辨率的原图特征。

### D7 · 纯净 U 型解码器与 D6 对照

D7 使用与 D6 相同的 ImageNet MiT-B2，全部参数可训练。瓶颈和三级解码各含两次 3×3 Conv、GroupNorm 和 SiLU，输出从深到浅为 512、256、128、64 通道。每次双线性上采样后用 1×1 卷积降维，再直接拼接 MiT 的原始跳连。F3 保留 320 通道，和 256 通道的上采样特征拼成 576 通道。训练用 S1–S4 四级监督，权重 8/4/2/1，推理仅用 S1。D7 无 DINO、无 ABC。D7 有 31,563,016 个参数，D6 有 25,226,376 个。因此比较反映整个解码器设计与容量的联合变化。

在已有 Six4475 及原始 D0、D6 记录的项目根目录运行：

```bash
python -m unittest test_d6 test_d7 -v
python run_d7.py --dry-run
python -u run_d7.py
```

- 固定单库划分 1337，训练种子 292。G1020 为 714/153/153，ORIGA 为 455/97/98。首次应为 2 组 reuse、2 组 new。预检核对 D0 清单、审计指纹、D6 完整历史及最佳检查点。队列只训练 D7，从原始预训练权重独立初始化，复用 D6 作为对照。沿用 256×256、batch 8、50 轮、AdamW、余弦学习率、AMP、缓存、强增强和缺标屏蔽。
- 训练产物在 `runs/plan_b/six4475/anatodino_b/backbones/d7/intra-<库>/split1337-seed292/`。中断后重新运行同一队列，匹配的已完成实验自动复用，断点齐全的未完成 D7 自动续训。检查失败时停止，不覆盖旧结果。
- 每组从最佳 mean Dice 检查点仅复算验证集，采用三视图 TTA、OC×OD 和 0.5 阈值。日志与汇总在 `runs/plan_b/six4475/paired_d6_d7/split1337-seed292/<时间戳>/`。`runs.csv` 记录单次实验、最佳及末轮表现、参数、训练验证耗时和 PyTorch 峰值显存。`comparison.csv` 对比 D7−D6 及两库等权宏平均。Dice 差为百分点，ASSD 和 HD95 差为 256 网格像素，vCDR MAE 差为比值。距离和误差越低越好。
- 仅复算已有最佳权重用 `python run_d7.py --report-only`。队列不执行交叉验证或测试集评估。

### D6 · G1020 和 ORIGA 的 MDC / RCA / NSSM 消融

在已有 D0 与 D6（训练种子 292、划分种子 1337）的 Six4475 环境中运行。沿用原有 MiT-B2 ImageNet 权重、256×256、batch 8、50 轮、AMP、强增强、缓存、三视图验证与 8/4/2/1 四级监督。单库独立训练，不进行交叉验证。队列只做训练和验证，不评估测试集。

```bash
python -m unittest test_d6 test_d6_abc -v
python run_d6_abc.py --dry-run
python -u run_d6_abc.py
```

首次预检预计复用两组 D6，按 B、C、A、ABC 顺序各训练两个库，共 8 组新实验。每库先核对原始 D0 协议、清单、审计指纹和完成的 D6 记录与最佳检查点。各组从相同预训练来源独立初始化，历史 D6 只用于对照。重跑会跳过已完成的匹配记录，配置和清单一致且断点齐全时自动续训。记录不匹配时停止。

- **A / MDC** 在四级投影上分别学习中心对称深度卷积核，按像素混合水平、垂直和径向响应。
- **B / RCA** 用 D2 构造查询，原始 F1 构造键和值。四头 9×9 局部注意力共享相关矩阵，按杯、盘沿和盘外三个区域分别归一化。两组差分按各自区域占比的几何平均值乘 2 加权，投影后加到最浅层跳连。
- **C / NSSM** 在 D2 上采样前分出两路 32 通道特征。四向扫描按行列重置，杯分支由两条边界引导，盘分支仅由盘界引导。递推使用 PyTorch，无需额外 CUDA 扩展。
- B 和 C 共享原始 D2 和停止梯度的 S2 预测，各自输出互不依赖。训练和推理均使用网络自身的预测。新增分支末端投影零初始化，使启用时的初始输出与相同种子的 D6 一致。保留缺失标注屏蔽逻辑。

仅补两两组合可用 `python -u run_d6_abc.py --variants ab ac bc`。对全部组合生成同一张对照表可用 `python -u run_d6_abc.py --variants b c a abc ab ac bc`。单独训练一个变体可用 `python -u plan_b.py datasets/Six4475 --model anatodino_b --backbone d6 --modules b --dataset g1020 --seed 292 --check-baseline`。D6 省略 `--modules` 或指定 `none` 保留原始基线。D1 的同名开关仍指旧 AnatoDINO 模块。

- 权重与历史在 `runs/plan_b/six4475/anatodino_b/backbones/d6/mdc_rca_nssm_v1/<组合>/intra-<库>/split1337-seed292/`。
- 队列日志与 `comparison.csv` 在 `runs/plan_b/six4475/d6_abc/split1337-seed292/<时间戳>/`。每完成一组更新一次。按最佳验证 mean Dice 选轮，`delta_*_pp` 表示相对同库 D6 的百分点差值。显存为 PyTorch 峰值分配量。单种子结果仅供筛选。

### D6 · 补齐四库并与 D0 做六库逐图配对

使用下节三种子实验中的共同种子 **292**，划分种子 1337。先保留六个 D0 及 RIM、G1020 两个 D6 的完整本地目录（含 `best.pt`、`run.json`、`history.json`）。沿用 analysis_v2 和 analysis_v3 的环境，需安装 matplotlib。无需旧的逐图 CSV 或概率图。

```bash
python -m unittest test_d6 test_paired_errors -v
python run_six_d6.py --dry-run
python -u run_six_d6.py
```

首次预检应有 8 个 reuse 和 4 个 new。仅允许补训 Drishti、ORIGA、REFUGE、Chákṣu 的 D6。沿用下节训练参数，关闭 ABC，逐库串行。重启同一命令会复用已完成的实验，符合原框架断点要求的未完成实验可续训。12 组全部完成后可用 `python -u run_six_d6.py --analysis-only` 仅重新分析。没有交叉验证、测试集推理或阈值调优。

按各自验证 mean Dice 最高轮次加载两模型。核对审计指纹、划分、监督有效性和权重元数据，共用同批验证图，复算两结构 Dice，与各自历史值相差超过 1e-5 即停止。默认使用三视图平均、视杯概率乘视盘概率和 0.5 阈值。六库验证共 669 张，OC 有效 634 张，OD 有效 669 张。G1020 仅盘标注的 35 张不计入 OC 与 vCDR。空预测按原指标处理，几何测量无法定义时仅纳入两模型均可计算的配对。

输出在 `runs/plan_b/six4475/paired_errors_d0_d6/split1337-seed292/<时间戳>/`。每次生成独立目录，不改动历史分析。只在内存中处理概率图。

- `summary.md`、`runs.csv` 和 `paired.csv` 给出选模、Dice、IoU、HD95、ASSD、vCDR、几何误差和理想校正。差值统一为 D6 减 D0，正负计数按数值方向。Dice 越高越好，绝对误差越低越好。mean Dice 为有效 OC 均值和有效 OD 均值的平均。重复原图或 ROI 按组配对重采样 5000 次，报告差值的 95% 百分位区间。区间不反映随机种子和划分变动。六库宏平均 `six_macro` 等权，`pooled_six` 按图汇总，`pooled_source` 保留旧五库口径（排除 Drishti，620 张 OC 有效）。
- `cup_quartiles.csv`、`partial_correlations.csv`、`perturbations.csv` 沿用 v2 的真实杯高分层、控制杯高的对比度偏相关与标注扰动。各库和各合并队列独立按真实杯高分组，两模型共用分组。同高按相对路径排序。四方向误差见 `paired.csv`，先逐图平均，正偏移表示欠覆盖。相对面积误差为正表示预测面积偏大。
- `inference_diagnostics.csv`、`calibration.csv` 和 `paired.csv` 复用 v3 的四种推理配置、仅 OC 阈值扫描、测量回归、Bland–Altman 和理想质心及面积校正。理想校正使用真值，增益反映可校正空间，不计入正式成绩。验证集同时用于选模，结论只作探索性分析。
- `private/per_image.csv` 含相对路径、两模型逐图测量与差值，仅留本地。不要上传逐图明细、图像、权重或概率图。

### D6 · RIM 和 G1020 三种子配对实验

固定 Six4475 的单库划分 `split_seed=1337`，对 D0、D5、D6 分别使用训练种子 292、293、294。按验证集 mean Dice 选择每次训练的最佳轮次。全程不做交叉验证或测试集评分。

| 模型 | 编码器 | 解码与监督 | 实验用途 |
| --- | --- | --- | --- |
| D0 | ImageNet MiT-B2 | 历史四尺度融合头、单监督 | 原始对照 |
| D5 | 同源 MiT-B2 与冻结 DINOv2-B/14 | 四层投影相加、U 形解码、四级监督 | 观察语义分支的增量 |
| D6 | 同源 MiT-B2 | D5 空间投影、同一 U 形解码与四级监督 | 移除 DINOv2 和语义投影，全部 25,226,376 个参数参加训练 |

三组都关闭 ABC。D5 和 D6 共用逐级解码及 S1–S4 缺标屏蔽损失，权重为 8、4、2、1。均沿用 50 轮、256×256 ROI、batch 8、AdamW 初始学习率 2e-4、余弦调度、AMP、缓存、强增强和三视图验证。训练种子相同会固定每轮的数据顺序与增强随机流，架构差异会影响随机层的初始权重。D6 不实例化 DINOv2，也无需其权重。

```bash
python -m unittest test_anatodino test_backbones test_d6 -v
python run_d6.py --dry-run
python -u run_d6.py
```

- 队列要求两个库已有完整的 D0 和 D5 种子 292 的 `run.json` 与 `history.json`。预检核对协议、数据指纹、划分和训练配置。首次应看到 4 个 `reuse`、14 个 `new`。正式运行前会加载并验证待训练模型的预训练权重。仍需原有的 `segbone.py`。
- 每库补 D0、D5 各两组，D6 三组。D0 和 D5 继续使用原目录规则。D6 保存到 `runs/plan_b/six4475/anatodino_b/backbones/d6/intra-<库>/split1337-seed<种子>/`。中断后重跑队列会复用完成的记录，并从配置匹配且具备断点的未完成实验续训。配置冲突时停止。
- 汇总目录为 `runs/plan_b/six4475/paired_d0_d5_d6/split1337-seeds292_293_294/`。每组训练日志独立追加。`runs.csv` 记录逐组最佳轮次、验证 Dice、末轮 mean Dice、参数量、训练与验证耗时和 PyTorch 峰值分配显存。历史 D0 若未记录同口径显存，该列留空。
- `summary.csv` 提供各库及两库等权宏平均的三种子均值和样本标准差。宏平均先在每个种子内计算，再跨种子统计。`paired.csv` 按同库同种子计算 D5−D6、D6−D0、D5−D0 的差值（百分点），同时列出三次差值的均值和样本标准差。D6−D0 反映解码结构与深监督的联合变化。固定划分的种子波动不能代表更换数据划分的不确定性。
- 只重新汇总已完成结果用 `python run_d6.py --report-only`。若需单独运行 D6，可执行 `python -u plan_b.py datasets/Six4475 --model anatodino_b --backbone d6 --dataset rim --seed 292 --check-baseline`。

### D2–D5 · 固定关闭 ABC 的骨干网络对比

已有 Six4475、原始 MiT-B2 单库结果（D0）和 AnatoDINO 的 `none` 结果（D1）时，在项目根目录运行以下命令。默认先 RIM 再 G1020，每库四组。D0、D1 只读取本地历史记录，无需重训。

```bash
python -m unittest test_anatodino test_backbones -v
python run_backbones.py --dry-run
python run_backbones.py --check-weights
python -u run_backbones.py
```

| 实验 | DINOv2-B/14 | 空间编码器 | 可训练参数 |
| --- | --- | --- | ---: |
| D1 | 全冻结 | 原轻量 CNN | 2,760,360 |
| D2 | 冻结原权重，12 层注意力的 Q、V 分别加入 LoRA，rank 8，alpha 16，上投影零初始化 | 原轻量 CNN | 3,055,272 |
| D3 | 仅训练第 10–12 个 Transformer 块，末端 LayerNorm 保持冻结 | 原轻量 CNN | 24,028,584 |
| D4 | 全冻结 | ImageNet ResNet-18，全部训练 | 12,928,456 |
| D5 | 全冻结 | D0 同源的预训练 MiT-B2，全部训练 | 25,964,616 |

D1–D5 均采用四层投影相加、U 形解码、四级缺标屏蔽监督。D4 空间分支使用 ImageNet 标准化；D5 沿用 D0 的 [-1, 1] 输入。D2–D5 全部可训练参数采用相同的 AdamW 初始学习率 2e-4 与原余弦调度。固定 256×256 ROI、280×280 DINO 输入、50 轮、batch 8、seed 292、split_seed 1337、AMP、缓存和三视图 TTA。仅按验证集 mean Dice 选模。此轮比较统一协议下的表现，未对各骨干分别调参。

- 预检读取两组对照的 `run.json` 与 `history.json`，检查划分、审计指纹、主要训练配置和 50 轮历史。权重检查会验证 DINOv2、[ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth) 和 MiT-B2 的 SHA-256，缺失时下载至 Torch Hub 缓存。D5 复用本地 `segbone.py`，缺少时先执行 `python setup_encoder.py`。无需新增依赖。
- 队列支持 `--datasets rim g1020` 和 `--variants d2 d3 d4 d5` 的子集。单组也可以执行 `python -u plan_b.py datasets/Six4475 --model anatodino_b --backbone d2 --dataset rim --seed 292 --check-baseline`。指定 `--backbone` 时强制 `--modules none`，拒绝其他组合。队列没有测试入口。
- 每组保存在 `runs/plan_b/six4475/anatodino_b/backbones/<编号>/intra-<库>/split1337-seed292/`。检查点保留 D2 的 LoRA 或 D3 的解冻块以及所有空间分支参数，冻结部分从原始权重恢复。中断后重跑同一队列可续训，已有目录缺少关键文件或配置不匹配时停止。
- 同级的 `backbones/summaries/d2_d3_d4_d5/` 存放分组日志与每库 CSV。每完成一组即更新，列出最佳验证轮次、OC/OD/mean Dice、相对 D0 和 D1 的差值（百分点）、总参数及可训练参数、训练与验证循环耗时及 PyTorch 峰值分配显存。

### AnatoDINO-B · 冻结 DINOv2-B/14 与独立消融

已在本地跑完 Six4475 的 MiT-B2 单库基线时，在项目根目录运行以下命令。先检查历史划分和训练协议，再下载并校验官方权重，最后按库串行训练。前两步无需 GPU 或预训练权重。

```bash
python -m unittest test_anatodino -v
python run_anatodino.py --datasets rim g1020 --dry-run
python dino_b14.py
python -u run_anatodino.py --datasets rim g1020
```

默认每库依次运行 `none a b c ab ac bc abc` 八组。只做单次固定划分训练和验证。使用 `--variants none abc` 可先比较两端，之后重跑全队列继续其他组合。队列依赖原始基线目录 `runs/plan_b/six4475/intra-<dataset>/split1337-seed292/` 中的 `run.json` 与 50 轮 `history.json`。正式训练要求 CUDA。每组固定 256×256、batch 8、50 轮、seed 292、split_seed 1337、AMP、缓存、强增强、AdamW 和初始学习率 2e-4。沿用三视图验证、OC×OD 后处理和验证 mean Dice 选模。

同一增强 ROI 分成两路。空间 CNN 在原网格上训练，冻结的 [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) 接收 280×280 的 ImageNet 标准化输入，取第 3、6、9、12 层的 20×20 特征。八组共享相同的双编码器框架、U 形解码器和四个监督头。各头按有效标签计算 BCE + Dice，S1 至 S4 权重依次为 8、4、2、1，归一化后求和。推理只输出 S1。

| 开关 | 位置和计算 | 关闭时 |
| --- | --- | --- |
| A · AGFA | 在 F1 至 F4 上各预测四个采样偏移，用 CNN 查询对 DINO 的局部键值加权，再门控融合 | 两路分别投影，将语义特征双线性对齐后相加 |
| B · DCRM | 在 E4 与 Decoder 4 之间，两组各四个可学习查询读取空间特征，双向交互，再写回 E4 | 直接传递 E4 |
| C · UBR | 在 D1 与 S1 之间，用 S2 的杯、盘概率计算逐像素不确定性，取两通道最大值，控制从 F1 重采样的细节修正量 | D1 直接进入 S1 |

B 的两组查询通过分割损失联合学习，未给查询单独加器官标签。启用 C 时推理仍需内部计算 S2。固定种子下公共层初始化一致。以 `none` 为消融对照，单模块分别与 `none` 比；从完整模型去掉 A、B、C 时分别比较 `abc` 与 `bc`、`ac`、`ab`。与历史 MiT-B2 的差值还包含编码器、预训练与解码器的变化。

单独训练一组可用以下入口。没有历史基线时省略 `--check-baseline`。

```bash
python -u plan_b.py datasets/Six4475 --dataset g1020 --model anatodino_b --modules ac --seed 292 --split-seed 1337 --epochs 50 --batch 8 --size 256 --check-baseline
```

- `dino_b14.py` 使用原生 PyTorch，下载官方无 register 的 `dinov2_vitb14_pretrain.pth` 至 Torch Hub 缓存并校验完整 SHA-256。已有同一文件时可跳过下载命令，给队列或单组命令加 `--weights /path/to/dinov2_vitb14_pretrain.pth`。保留该文件供续训和推理使用，正式检查点省略冻结编码器，加载时会重新验证权重。
- 输出按 `runs/plan_b/six4475/anatodino_b/<组合>/intra-<库>/split1337-seed292/` 隔离。队列中断后可重跑原命令，已有目录走续训校验，缺失检查点时停止。单组入口续训需加 `--resume`。
- 队列在 `runs/plan_b/six4475/anatodino_b/summaries/<组合列表>/` 按库写 CSV，含最佳轮次、三项验证 Dice、相对历史 MiT-B2 和本队列中 `none` 的百分点差值、参数量、训练与验证循环用时及 PyTorch 峰值分配显存。该显存值不含其他进程或 CUDA 上下文。

### MiT-B2 ABC · 单次固定划分

已准备 Six4475 和之前 MiT-B2 单库基线时，以下命令只运行 G1020 一次。默认仅训练和验证，不运行交叉验证，不自动评估测试集。

```bash
python -m unittest test_abc -v
python -u plan_b.py datasets/Six4475 --mode intra --dataset g1020 --model mit_b2_abc --seed 292 --split-seed 1337 --epochs 50 --batch 8 --size 256 --check-baseline
```

- 复用原有 `segbone.py` 和 ImageNet 权重。新环境先安装依赖并执行 `python setup_encoder.py`。ABC 仅依赖现有 PyTorch，无需安装 Mamba 扩展或 SegDINO。
- `--check-baseline` 核对同一输出根目录下原始 MiT-B2 的 `run.json`，包含训练、验证、测试文件清单、Six4475 审计指纹、协议和主要训练参数。不需要加载旧模型。无历史基线时可省略该参数。只检查时追加 `--dry-run`。
- 结果保存在 `runs/plan_b/six4475/mit_b2_abc/intra-g1020/split1337-seed292/`，含 `best.pt`、`last.pt`、`history.json` 和 `run.json`。中断后在原命令末尾追加 `--resume`。更换单库只改 `--dataset`。未指定 `--model` 时仍运行旧基线。
- A 在四层使用普通 1×3、3×1 和 1×7、7×1 深度卷积，两个方向对分别融合后执行双向通道注意力，保留输入残差。前三层的 B 与 A 接收同一份原始特征。B 使用标准差为 0.05 周期/像素的互补高斯频率掩膜，低频门控高频，拼接投影后直接输出，无输入残差。两分支按通道拼接，以 1×1 卷积映射至 64 通道。
- 最深层沿 F4 → A → C → D4 传播。C 的 SS2D 用 128 个内部通道、8 维状态，在行列正反四个序列上分别选择性扫描，恢复空间顺序后取平均。GAP 门控按通道缩放，最后加一次输入残差。FFT、通道相似度和选择性扫描使用 FP32。
- D4 至 D1 逐级双线性上采样并与对应跳连拼接。四个解码层各产生 OC、OD 两通道 logits，训练时插值至输入大小，S1 到 S4 的 BCE + Dice 按 8、4、2、1 加权后除以 15。每一头都屏蔽缺失标注。验证和推理只取 S1，沿用三视图 TTA、OC×OD 和原来的验证集选模方式。

### SegDINO-S 原始架构基线

在 [SegDINO 作者代码](https://github.com/script-Yang/segdino_v2/tree/0965c799757924f25d5f870c177b5cb655258552)上适配 Plan B。使用 [DINOv3 ViT-S/16](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) 的第 3、6、9、12 层特征，原始 TPA 和单个 SAD 解码器（256 通道，GroupNorm）。仅将末层改为两个独立 logits（OC、OD），共 24,901,002 个可训练参数。跟随作者训练脚本全量微调。未加入双解码器、几何校正或边界细化。

1. 在项目根目录执行 `python setup_segdino.py`。脚本从两个固定提交下载源码及各自许可证，校验解包后的 SHA-256，保存在本地 `_segdino_vendor/`。已有的 PyTorch 2.5.1 环境无需替换。此模型不依赖 `segbone.py`。
2. 使用下列任一官方渠道提供的 ViT-S/16 LVD-1689M 权重，遵守 DINOv3 许可。两种格式均在内存中严格加载到同一个 Meta 编码器。请勿提交权重、访问令牌或授权链接。
   - [Meta](https://github.com/facebookresearch/dinov3#pretrained-models) 原始 PyTorch 文件默认路径为 `weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`，校验 SHA-256 前缀。运行 `python run_segdino.py --check-weights` 仅检查权重与合成输入前向。
   - [Facebook 官方 Hugging Face 仓库](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) 需本人申请访问权限。获批后将原文件保存为 `weights/model.safetensors`，执行 `python -m pip install safetensors==0.6.2`。加载前检查版本 `114c1379950215c8b35dfcd4e90a5c251dde0d32` 对应文件的完整 SHA-256。执行 `python run_segdino.py --weights weights/model.safetensors --check-weights`，通过后给下方两条 `run_segdino.py` 命令都追加 `--weights weights/model.safetensors`。单库 `plan_b.py` 也接受该参数。续训时保持路径一致。
3. 已有六库 MiT-B2 单库结果时，使用以下命令。前两步分别检查实现与本地历史划分。最后一步要求 CUDA，按 G1020、ORIGA、REFUGE 顺序独立训练，每库重新加载同一份预训练权重。

```bash
python -m unittest test_segdino -v
python run_segdino.py --dry-run
python -u run_segdino.py
```

- 对比脚本会核对各库原有 `run.json` 的划分清单、数据审计指纹和共享设置，并检查 50 轮历史完整性。发生中断可重跑最后一条命令，已有目录走 `--resume`，缺少 `last.pt` 时停止。默认只做训练与验证，无测试集评分。按验证 mean Dice 选最佳轮次，在 `runs/plan_b/six4475/segdino_s/validation_comparison.json` 汇总两模型及差值。
- 实验固定 256×256、batch 8、50 轮、seed 292、split_seed 1337、AMP、缓存、强增强、三视图 TTA 与原有 OC×OD 后处理。增强后从 ROI 的 [-1,1] 转为 ImageNet 标准化输入。沿用缺标屏蔽的 BCE + Dice、AdamW、梯度裁剪和余弦调度。SegDINO-S 初始学习率按作者配置取 1e-4，历史 MiT-B2 为 2e-4。两者预训练、归一化和学习率不同，差值反映整套基线表现。后续模块消融应固定 SegDINO-S 配置。
- 无历史结果也能直接使用 `python plan_b.py datasets/Six4475 --model segdino_s --dataset g1020 --seed 292 --split-seed 1337`。输入边长需为 16 的倍数。可追加 `--dry-run` 仅检查划分，或追加 `--resume` 从相同配置恢复。显式 `--weights random` 仅用于调试，输出到独立的 `segdino_s/random/`。省略 `--model` 时沿用 MiT-B2 和原目录。
- 单元测试仅用合成数据，模拟预训练文件以验证严格加载逻辑。若另有 `transformers==4.56.0`，还会运行四层特征数值对照测试，正式训练无需安装 Transformers。正式训练前请确认日志输出了真实权重的完整 SHA-256。旧的自定义分析脚本若直接构造 `Baseline()`，加载新检查点时应改用 `model.build_model(ck.get("plan", {}).get("model", "mit_b2"))`。

### 4,475 条记录的完整协议

已配置 A0 且 `datasets/Fundus` 可用时，在 WSL 项目目录执行以下命令。尚未准备 DoFE 时请先看下方安装与数据准备说明。

```bash
python prepare_six.py --full
python plan_b.py datasets/Six4475 --mode zero --dry-run
```

- 需要 curl。自动复用 `datasets/cache-six` 中通过 SHA-256 校验的文件，首次下载约 4.56 GB。生成 `datasets/Six4475` 并逐图检查。重复执行只复验。保留原有的 `datasets/Six` 和四域文件。请预留 10 GB 空间，不支持稀疏文件的文件系统预留 25 GB。
- 以上命令只准备数据和检查划分。训练时移除 `--dry-run`，实验输出使用 `runs/plan_b/six4475/`。完整协议的训练、恢复和测试均需新版代码与原始 `audit.csv`。独立读取掩膜 PNG 会遗失标签有效性信息。
- 五库混合的零样本协议将 Drishti-GS 全部 101 张留出。其余 4,374 条记录按每库约 15% 留作验证，默认训练 3,717、验证 657。论文补充材料第 6.4 节未给出五库内部的确切验证数。该协议与下表的六次单库实验分开运行。

**单库模式**按 [WHiMD-Net 补充材料第 8 页表 S11](https://ars.els-cdn.com/content/image/1-s2.0-S0950705126022380-mmc1.pdf) 对齐各库数量。例如 `python plan_b.py datasets/Six4475 --dataset g1020 --dry-run`。

| 参数 | 总数 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: | ---: |
| rim | 159 | 111 | 24 | 24 |
| chaksu | 1,345 | 941 | 201 | 203 |
| drishti | 101 | 71 | 14 | 16 |
| g1020 | 1,020 | 714 | 153 | 153 |
| origa | 650 | 455 | 97 | 98 |
| refuge | 1,200 | 840 | 180 | 180 |
| 六次合计 | 4,475 | 3,132 | 669 | 674 |

**有效标签与重复样本**

- 全部保留 4,475 条记录。4,245 条同时有杯盘标注，229 条只监督视盘，1 条只监督视杯。G1020 的 JSON 中有 226 条仅标盘，3 条将两个轮廓都标作盘，这 3 条按面积较大的多边形生成盘掩膜。1 条只有杯轮廓且定位框与轮廓不一致，按杯外接框长边的 3 倍居中裁剪。该单例和双盘轮廓属于待复核样本。[G1020 原论文](https://arxiv.org/abs/2006.09158)描述了 230 张视杯不可见的情况，不能仅凭数量认定本镜像的 230 条单目标记录均与之对应。
- 训练对有效的图像与结构组合平均 BCE 和 Dice 损失。验证及测试分别计算有真值的 OC 和 OD，空缺字段写为 null 或留空。报告 `oc_valid`、`od_valid`、`paired_n` 及 `vcdr_valid`。主指标 `mean_dice` 为两个结构各自均值的平均，`paired_mean_dice` 只使用双标注样本。vCDR 还要求预测盘高非零。预测为空的次数仍作为模型诊断统计。KBS 未明确给出缺标处理规则，这里采用项目自己的规则。
- Chákṣu 保留 7 对重复原图，按记录计权，共计 4,468 个不同的原图文件哈希。按原文件或 ROI 像素哈希相同进行合并分组，避免同组跨训练、验证、测试。使用 `--patients` 时再合并患者组，优先保持组完整，数量可能偏离表格。未提供患者映射时无法保证患者隔离。默认划分种子仍为 1337。
- 本项目重划原始集合，不能声称复现论文患者名单或官方测试成绩。除沿用 DoFE 已裁 ROI 的两库外，其他四库均用真值辅助裁剪，包括评估样本。结果反映给定 ROI 的分割性能。原始来源、授权与预处理见下节。

### 4,238 张双标注去重对照


已有 A0 的 WSL 环境和 `datasets/Fundus` 时，在仓库根目录运行以下命令。新环境先按下文准备 DoFE。需要系统命令 curl，建议在 WSL 的 Linux 文件系统中预留 10 GB，若文件系统不支持稀疏文件则预留 25 GB。

```bash
python prepare_six.py
python plan_b.py datasets/Six --mode zero --dry-run
```

第一条命令下载约 4.56 GB 的选定数据，校验每段 SHA-256，按源文件名配对并检查标签，生成 `datasets/Six`。下载中断后重复执行即可，转换阶段中断会重新转换。成品已存在时只复验，不覆盖。第二条命令仅检查五库训练、Drishti-GS 留出方案，默认按图像划分为训练 3516、验证 621、测试 101。六库运行目录单独位于 `runs/plan_b/six/`。

| 数据集 | 收集张数 | 通过检查 | 来源与标注 |
| --- | ---: | ---: | --- |
| RIM-ONE-r3 | 159 | 159 | DoFE Domain2 |
| Drishti-GS | 101 | 101 | DoFE Domain1 |
| REFUGE | 1200 | 1200 | [镜像](https://www.kaggle.com/datasets/prodeepkumar/refuge-dataset)的 train、val、test 各 400 张及 Disc_Cup_Masks，独立于旧版 800 张 |
| ORIGA | 650 | 650 | [镜像](https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets)的 Images 和同尺寸 Masks，原 MAT 与去边图像宽度可能不同 |
| G1020 | 1020 | 790 | 同一镜像，核对 JSON 和像素标签，排除 229 张仅盘、1 张仅杯 |
| Chákṣu | 1345 | 1338 | [原作者 Figshare v2](https://doi.org/10.6084/m9.figshare.20123135.v2)，Train 1009 和 Test 336，采用 STAPLE 杯盘融合标注 |
| 总计 | 4475 | 4238 | 双目标分割 |

- 根据各数据集的授权条件使用数据并引用原作者。Chákṣu 采用 CC BY 4.0，引用[数据论文](https://doi.org/10.1038/s41597-023-01943-4)。镜像可访问性和版本可能变化。所有图像、掩膜、缓存和逐图清单只留本地。缓存 `datasets/cache-six/*.partial` 只含选中区段，不要作为完整 ZIP 解压。可传入 `--dofe`、`--dest`、`--cache` 自定义目录。
- `audit.csv` 记录源划分、排除原因、原文件哈希、裁框、杯越界像素数及 ROI 哈希。`six.json` 给出实际数量。Chákṣu 对红通道取 >128，杯越界超过杯面积 5% 时剔除，其余取杯盘交集。此次 31 张有少量杯越界。Chákṣu 中发现 7 对文件哈希相同的图像，每对按归档顺序只保留第一张，另 7 张在清单标为 duplicate。 检查原图文件和 ROI 的精确重复，不能排除近重复或同患者多张图。
- **仅用于已定位 ROI 分割**。DoFE 两库沿用现有 800 像素 ROI。其余四库使用真实视盘外接框中心及长边的 1.5 倍向上取整到 32 的倍数，裁成正方形并缩放至 512 像素，掩膜采用最近邻插值。包含测试样本在内都依赖标注定位，不能据此报告全自动定位性能。这个版本与 WHiMD-Net 的自动定位加回退、样本筛选不同。缺少视杯标签的 G1020 图保留在缓存中，不当作负样本。
- 六库模式按图像重新划分，可能将原官方测试图用于训练，结果只能作为内部重划实验。保留官方测试集的正式评测应另建划分。单库示例为 `python plan_b.py datasets/Six --dataset g1020 --dry-run`。检查原四域仍用 `python check_data.py datasets/Fundus`。

### 快速消融（原 DoFE 目录）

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

六库完整协议请用 `datasets/Six4475`，去重对照请用 `datasets/Six`。两种目录的图像来源、标注定位方式和样本筛选不同，请在报告中分别列出。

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
