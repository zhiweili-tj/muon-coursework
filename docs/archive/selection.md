# 回归比较与早期图像选参

[早期实验目录](README.md) · [查看定稿图表](../figures-and-tables.md)

> 以下为早期记录。图表编号和“本版”指当时的稿件，命令从仓库根目录执行。

以下命令在仿真包解压后的根目录执行。回归数据由固定种子生成。图像训练采用原始 IDX 文件与已附的划分。本节用于复算原有图表和训练，新增对照见上文。

| 问题 | 命令 | 对应输出 |
| --- | --- | --- |
| 同一步长下，对精确方向能给出多紧的界？ | `python source/check_convergence.py` | results/convergence_summary.csv 的 exact_bound_same_eta 列 |
| 原有动量轨迹上的两个方向分别能降多少？ | `python source/direction_linesearch.py` | results/direction_linesearch_steps.csv |
| 换成无动量路径后，排序和幅度还一样吗？ | `python source/reverse_path_linesearch.py` | results/reverse_path_steps.csv、reverse_path_seeds.csv、reverse_path_summary.csv |
| 绘制方向胜率、路径上的损失差及 96 步终点风险比 | `python source/plot_momentum.py` | figures/momentum_trials.*、figures/momentum_endpoints.*、results/direction_linesearch_seeds.csv |
| 绘制训练全程和首次领先的局部曲线 | `python source/course_evidence.py` | figures/anytime.*、figures/warmup.*、results/anytime_brier.csv |
| 复画原实验的预算比较与早期检查的损失曲线 | `python source/plot_results.py --budget-figures` | figures/budget_comparison.*、figures/check_timing.* |
| 相较于零检查，多用 40 次检查的收益与用时 | `python source/budget_cost.py` | results/budget_cost_pairs.csv |
| 按两个开发种子重选学习率、按五对确认种子重算测试结果 | `python source/summarize_image_boundary.py` | results/image_boundary_summary_both.csv |
| 核对两档 Muon 学习率、四种检查成本、方向与损失的计数 | `python source/coursework_summary.py` | results/image_lr_within_muon.csv、results/check_cost_summary.csv；计数见终端 |
| 准备图像训练输入 | `python source/fetch_image_inputs.py` | 下载并按 results/image_boundary_inputs.csv 核对 8 个压缩文件 |
| 复跑新图像实验 | `python source/image_lr_boundary.py`、`python source/image_lr_boundary.py --budget time` | 默认写入 reproduced/image_boundary，保留已完成的配置以便中断后续跑 |
| 汇总自己重跑的图像实验 | `python source/summarize_image_boundary.py --results reproduced/image_boundary` | 对应目录下的 image_boundary_summary_both.csv |

两条回归轨迹都在峰值学习率 0.1 下比较第 33 至 96 步。在每个起点施加相同的权重衰减后，用全部训练样本分别求两条射线的最优非负步长。用（动量方向最低损失减当前批次方向最低损失）除以衰减后的起点损失，先在一条轨迹的 64 步内平均，再对 12 个种子取中位数。源表保留负值与平局。回归与绘图的复核环境为 Python 3.12、NumPy 2.3.5、Matplotlib 3.11.2；图像实验用单独的原版环境，见下文。

在 image_lr_within_muon.csv 中，开发阶段汇总两个种子的验证交叉熵，确认阶段汇总五个新种子的官方测试交叉熵。档位内对照按 0.00125 减去 0.0025 计算。原 92 次实验的限时确认只运行了入选的 0.00125，因此另一档与配对统计量留空。check_cost_summary.csv 的损失降低量取零检查减去按均衡概率安排的 40 次检查，使用拟合策略时的五个种子。新预热图中的种子编号按每项任务内的原始种子值升序排列。

## 原 92 次图像学习率边界实验

原稿的两种图像任务都曾把 AdamW 的隐藏层峰值学习率选在候选上界 0.006，把 Muon 选在下界 0.0025。我们把这两档在同一台机器上重跑，并分别增加 0.012 和 0.00125。实验只检查原网格外相邻的一档。沿用原配方的每步峰值衰减比例 0.0003、其他参数的学习率 0.003、128 个样本的小批、梯度范数裁剪 1、线性预热与余弦日程。两种方法共用相同初始化与抽样规则，隐藏层分别用 AdamW 或原实现中的五次 Newton–Schulz Muon，其余参数均由 AdamW 更新。

两个预算独立选学习率。第一种每次固定训练 3600 步，第二种累计训练更新约 10 秒，以完成最后一次更新为停止点。两种方法各从旧值与外侧值中选一个，比较两个开发种子在 6000 张验证图上的末交叉熵，取平均值较低的档位；同分保留旧值。数据划分直接读取归档的 split_indices.npz。MNIST 的开发种子为 2003、2011，Fashion-MNIST 为 1901、1907。确认阶段每项任务另用五个种子，MNIST 为 412101–412105，Fashion-MNIST 为 412201–412205。两种预算复用相同的确认种子，预算间结果有配对关系。每项任务和预算先保存锁定配置，再在官方 10000 张测试图上检查。固定步数确认还保留了另一个学习率，以便检查边界敏感性；主比较始终使用开发阶段锁定的设置。总计固定步数 16 次开发、40 次确认，限时 16 次开发、20 次确认。

限时训练在 Apple M5、macOS 27.2.1、arm64、Python 3.12.14、PyTorch 2.3.0 CPU、NumPy 1.26.4、SciPy 1.13.0、scikit-learn 1.4.2 下串行运行，PyTorch 使用两个算子内线程、一个算子间线程，采用确定性算法。各方法的初批和初值相同，固定步数的全程批次序列也相同。限时组由各自计时决定步数，实际处理的是同一抽样序列长短不同的前缀。定时从计算本次日程系数开始，包括抽批、模型前向、梯度反传、裁剪和优化器更新，排除模型初始化、数据加载、验证/测试和记录哈希的时间。每个阶段先用独立的临时模型预热内核，再按固定顺序在每个种子内交错两种方法；每次正式训练全部重新初始化。记录 actual train_seconds 和 steps 以便复核。原机器的限时结果要单独解读，同为 10 秒并不保证同样多的更新。

### 在解压目录复算

装好原图像任务所需的 PyTorch、NumPy、SciPy 和 scikit-learn，将两套公开的压缩 IDX 文件按 results/image_boundary_inputs.csv 中给出的来源准备好。MNIST 数据目录为 preparation/supplement_plan_20261115/data/mnist/；Fashion-MNIST 为 preparation/coursework_completion_20261112/data/。该 CSV 记录每个输入的字节数、MD5 与下载地址。在本次实际复验前已对 gzip、IDX 维度和归档划分完成核对。

```sh
python source/image_lr_boundary.py --budget steps --output boundary-replay
python source/image_lr_boundary.py --budget time --output boundary-replay
python source/summarize_image_boundary.py --results boundary-replay
```

使用一个新的输出目录可从头重算所有作业；已生成部分完成记录的目录支持从已有记录继续。复现限时组时请串行执行，设备与负载会改变完成的更新数。开发表、确认表和冻结的学习率按数据集、预算分别保存。image_boundary_summary_both.csv 的差值为 Muon 减 AdamW 的测试交叉熵；区间为每个任务、每种预算内五对独立确认种子的逐项 95% 配对 t 区间，未做多重比较校正。
