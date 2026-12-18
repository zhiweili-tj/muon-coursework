# 限时训练与检查成本

[早期实验目录](README.md) · [查看定稿图表](../figures-and-tables.md)

> 以下为早期记录。图表编号和“本版”指当时的稿件，命令从仓库根目录执行。

在仿真包解压后的根目录运行下列命令。只想核对报告，可以直接读取归档的 CSV，不必训练。图像训练使用固定的验证划分与原始 IDX 文件，矩阵回归按给定种子生成数据。

| 研究问题 | 复算归档结果 | 结果位置 |
| --- | --- | --- |
| 把 Muon 的学习率减半，在 10 秒内能否降低测试损失？ | `python source/summarize_paired_time_rates.py` | `results/paired_time_rates_by_seed.csv` 和 `paired_time_rates_summary.csv` |
| 给两档学习率相同的 20,000 步，两者的差距有多大？ | `python source/horizon_effects.py` | `results/horizon_effects_by_seed.csv`、`horizon_effects_summary.csv` 和 `figures/horizon_effects.pdf`、`.svg`、`.png` |
| 只换一步的矩阵方向，多少收益能保留到终点？ | `python source/one_step_followup.py` | `results/one_step_followup_forks.csv`、`one_step_followup_seeds.csv` 和 `one_step_followup_summary.csv` |
| 冻结检查策略，在留出种子上多花的时间能换来多少改善？ | `python source/heldout_check_cost.py` | `results/heldout_check_pairs.csv` 和 `heldout_check_summary.csv`；96 条原始记录在同目录的 `heldout_check_runs.csv` |

**学习率与训练时长。** 原图像学习率边界实验共 92 次训练，其中固定 3,600 步 56 次、限时 10 秒 36 次。原来的限时确认只运行了开发阶段选中的配方。补充实验在同一台 Apple M5 上，用相同的五个确认种子分别重跑每项任务的两档 Muon 学习率。两种数据集各得五对 10 秒训练，共 20 次。每个种子的两档紧邻运行，同一任务内交替安排先后，两项任务合计各档先跑五次。一次更新的计时包括抽样、前向、反向、梯度裁剪和参数更新，加载和评估另计。每对训练核对初始权重与首批哈希，限时结果随机器与负载变化。原 10 秒记录仍用于复算原实验的配方比较；新增两档差值只用这次相邻重跑的结果。原始文件为 `results/paired_time_rates_mnist.csv` 和 `results/paired_time_rates_fashion.csv`。

另做 20 次固定 20,000 步训练，两任务仍各用五对相同的种子和两档学习率。在看到新配对结果前，根据原实验 Muon 在 10 秒内平均运行的 22,132 步（MNIST）和 19,868 步（Fashion-MNIST），取相近的整步数 20,000。两档在每对训练中共享完整的批次序列，学习率日程按实际设定的总步数走完。原始文件名为 `long_step_rates_mnist.csv` 和 `long_step_rates_fashion.csv`，均在 `results/`。三种预算的效应都取 0.00125 减去 0.0025 的官方测试交叉熵，负值表示较小学习率的测试损失较低。预算间的差异也先在同一种子内计算，再对五对种子取均值和逐项 95% 配对 t 区间。固定 20,000 步可以检验两档的差距在相同的长训练步数下是否仍出现。与 3,600 步相比，累计抽样数、按步执行的衰减次数及学习率日程长度同时改变，这项对照不能把三者的贡献拆开。

**在原轨迹上只换一步。** 对 12 个种子、三个输入协方差条件数的原 Muon 轨迹，分别在第 33、49、65 步把动量方向换成当前批次方向，缩放到相同长度，保留本来应更新的动量缓冲。每个分叉都从未经干预的状态单独开始。此后两条路径采用同一批次序列和日程，分别根据各自的梯度继续做常规 Muon 更新。共 108 个分叉，检查干预后第 1、4、16、32 步以及训练终点第 96 步。损失和总体超额风险分别用干预前该量的数值归一化，先在同一种子内平均，再报告种子间中位数和四分位数。复算所需原始回归参数及 96 步轨迹随包提供。

**在留出种子上检验 40 次步长检查。** 沿用原来留出检验的六个种子，以及在拟合种子上固定的早、中、晚三种检查策略的抽签概率。每项任务有两个优化器，同一训练块内共享初始权重和整个 1,200 步的批次序列，分别运行零次检查、早期检查、中期检查、晚期检查四种安排。总计 2 个数据集 × 2 种优化器 × 6 个种子 × 4 种安排，共 96 次训练。按固定概率加权后三种安排的时间和验证交叉熵，与同一种子的零检查结果配对。收益取零检查减加权 40 次检查，正值表示验证损失降低。置信区间为逐项 95% 配对 t 区间，`p_ce_holm4` 对四种情景的交叉熵检验做 Holm 校正。这组记录只读取训练集和验证集。比较固定了步数，若给零检查组相同的训练时间，它能多做几步以及多降多少损失，仍是另一个问题。

### 重新训练与复画

原图像训练环境为 Python 3.12、PyTorch 2.3.0 CPU、NumPy 1.26.4、SciPy 1.13.0 和 scikit-learn 1.4.2。分叉回放用 Python 和 NumPy，运行脚本所导入的绘图模块需 Matplotlib；绘制三种预算图需 NumPy、Matplotlib、SciPy 及系统中文字体。原实验依赖记录在根目录 `requirements.txt`。本次交付使用 Matplotlib 3.11.2 导出新增图件。本机训练使用两个算子内线程、一个算子间线程。先准备原始图像，再逐条执行训练，以便比较计时：

```sh
python source/fetch_image_inputs.py
python source/paired_time_rates.py
python source/long_step_rates.py
python source/heldout_check_cost.py --train
```

以上训练写入 `reproduced/paired_time_rates/`、`reproduced/long_step_rates/` 和 `reproduced/check_cost/`。按自己的重跑数据汇总时，分别运行：

```sh
python source/summarize_paired_time_rates.py --timed reproduced/paired_time_rates
python source/horizon_effects.py --timed reproduced/paired_time_rates --extended reproduced/long_step_rates --output reproduced/horizon_effects --figures reproduced/figures
python source/heldout_check_cost.py --output reproduced/check_cost
```

如果换了平台或 PyTorch 版本，同号种子生成的初始权重可能改变。跨预算配对需要初始权重和首批样本完全一致。可以在新环境先复跑短日程，再统一从本机记录复算：

```sh
python source/image_lr_boundary.py --budget steps --output reproduced/image_boundary
python source/summarize_paired_time_rates.py --fixed reproduced/image_boundary --timed reproduced/paired_time_rates
python source/horizon_effects.py --historical reproduced/image_boundary --timed reproduced/paired_time_rates --extended reproduced/long_step_rates --output reproduced/horizon_effects --figures reproduced/figures
```

本轮增加的图像训练是 20 次限时学习率复验、20 次长步数对照及 96 次检查成本复验，共 136 次。矩阵回归的 108 个局部分叉另计。下方保留原 92 次边界实验和更早实验的说明与数据入口。
