# Muon 的矩阵更新与步长选择 · 仿真代码

## 论文第 18 页的复算命令

在解压目录执行。重画图 1 至图 4 和汇总表 1、表 2 使用包内记录，不需下载图像。重新计算轨迹会写回 `results/`。建议把新结果与压缩包中的原记录分开保存。下文早期实验保留了当时的图号，本版以 PDF 的第 18 页为准。

- **矩阵回归和收敛核查**使用 Python 3.12、NumPy 2.3.5，绘图使用 Matplotlib 3.11.2 和系统中文字体。表 A1 用 `python source/check_convergence.py` 复算。用 NumPy 1.26.4 另算一次可以核对第 10 页的环境比较，先保存两次的 `results/convergence_summary.csv`，按 `method` 和 `T` 对齐，比较 `best_nuclear` 及 `violations` 是否大于零。
- **限时训练与图像统计**使用 Python 3.12、NumPy 1.26.4、SciPy 1.13.0、PyTorch 2.3.0 和 scikit-learn 1.4.2。表 B2 来自首轮限时训练，表 2 是两档峰值在同一批种子上的重新计时。两表的测试结果分别保存在 `results/image_boundary_summary_both.csv` 和 `results/paired_time_rates_summary.csv`。限时重训受机器和负载影响。
- **第 15 页字符预测**见 `拓展实验_矩阵与预算/context/`。在 `effects.csv` 取 `group=all`。完整上文一行为 Muon 减 AdamW，文中以“少了多少”表述，取相反数并对调区间端点。上文从 4 个字符增加到 64 个时，两组降幅之差见 `context_gain_interaction_L4_L64`。逐种子记录在同目录的 `results.csv`。
- **附录图件**用 `python source/plot_geometry.py` 重画图 A1，用 `python source/course_evidence.py` 重画图 A2，用 `python 拓展实验_矩阵与预算/rotation/plot_rotation.py` 重画图 B3。图 B3 保存在脚本所在目录。图 C1 的逐时点记录在 `preparation/phase_budget_20261122/` 下的 `mnist/curves.csv` 和 `fashion/curves.csv` 中。

## 重画正文中的图 1 至图 4

在仿真包的解压目录运行下列命令。

- `python source/plot_local_descent.py` 从二次函数的解析式画图。起点是对角矩阵，其两个对角元素为 3 和 1。两条射线分别沿负极因子和按谱范数归一化的负梯度。图中标出每条射线上使函数最小的步长。这幅图无需实验数据。
- `python source/plot_regression_directions.py` 用已有回归记录重画图 2。左图取 `results/regression_directions.csv` 中条件数为 64 的 12 条轨迹，比较实际更新与两个参照方向的距离。右图按 `results/regression_exact_polar.csv` 中全部 3456 个位置计算，在每个给定阈值上，画出动量与完整梯度两个精确极因子的距离不小于该阈值的位置占比。条件数 1、16、64 各有 1152 个位置，达到误差阈值 1 的分别有 1097、1103、1106 个，共 3306 个（95.7%）。
- `python source/plot_fork_persistence.py` 重画图 3。训练损失差以始终用动量的一组为参照，减去只换一步方向那组的损失，再除以参照组的同期损失。左图从替换当步起，观察第 1、4、16、32 步。每个种子先平均自己的九对模型，第 96 步的种子中位数为 0.87%。不同替换时刻距终点的步数不同，因此终点单独绘制。右图每个圆点是一对模型的终点差，横坐标保留原值，上下错开只为避免重叠。有 78 对是只换一步方向的那组损失较低，另外 30 对是始终用动量的那组损失较低。训练损失和超额风险的各时点汇总可在附录 B 表 B1 核对。

要核对两条路径接下来各降了多少损失，在 `one_step_followup_forks.csv` 中用 `seed`、`condition`、`fork` 匹配每次替换当步（`horizon=1`）与训练终点（`step=96`）。分别用替换当步的 `loss_reference` 和 `loss_branch` 减去同一路径的终点损失。两者在 108 对中都为正，每次都是原路径的下降量更大。这里比较的是两端之间的净下降，不能据此判断中间每一步的变化。

三幅图分别保存为 `figures/local_descent`、`figures/regression_directions` 和 `figures/fork_persistence`，每幅均有用于排版的 PDF、可编辑的 SVG 和用于预览的 PNG。

运行 `python source/plot_fashion_schedule.py` 重画图 4。左幅给出首轮逐时点的配对差与 95% 区间，右幅比较新种子在短、长日程下的验证损失。每条细线连接同一种子、同一峰值下的两个损失值。图注给出两项损失增量之差及其 95% 配对区间，各峰值的损失增量及其区间见正文附录 B。`results/fashion_schedule_confirm_summary.csv` 保留这些统计量的完整数值，主要比较为 `interaction`，即小峰值的损失增量减去大峰值的损失增量。

## 学习率选择对开发种子的敏感程度

以下两条命令在解压后的仿真包根目录运行，使用 Python 标准库和包内记录即可复算，无需训练或获取图片。

- `python source/selection_sensitivity.py` 读取首轮两个开发种子的验证结果。在每个任务、每种预算下，分别用两个种子与只保留一个种子的结果选择隐藏矩阵的学习率峰值。输出 `results/selection_sensitivity.csv` 有 12 行，含四个双种子结果和八个单种子结果。这里复用的是首轮开发数据。
- `python source/repeat_peak_selection.py summarize` 用 `results/repeat_peak_selection_runs.csv` 的 32 条新训练记录重算 `results/repeat_peak_selection_summary.csv`。两个任务各有四个新开发种子，每个种子都比较两档峰值和两种预算。选择依据是终点验证交叉熵。每个种子和每个两种子组合的计数都来自这四个种子，不能当作额外的独立试训。结果可与附录的开发种子复验表对照。

如需重新训练，先按本包原有图像训练说明准备 IDX 图片、固定划分和 PyTorch，再运行 `python source/repeat_peak_selection.py train`。每个模型都从头训练，选择峰值时不读取测试图或测试标签。默认输出目录为 `reproduced/peak_selection/`，重新训练应使用空目录。限时组按实际用时训练。不同 CPU 或负载下完成的步数可能不同。


## 课程论文版的离线复算

从仿真包解压目录运行下列命令。前三条读取已有训练记录，后两条重新计算矩阵回归轨迹。它们都可以离线运行。

- `python source/regression_grid_check.py summarize` 从保留开发与确认标记的逐训练记录复算回归实验在两种风险尺度下的配对比值，写入 `results/regression_prediction_risk.csv`（逐条件及合并，共 8 行）。各方法分别用三个开发种子选定学习率，24 个确认种子各有三个条件数。每次先给有、无动量两种方法各自的超额风险加回不可约损失 0.0032，再在相同种子和条件内求比值，即可估计总预测风险比。前者反映可由模型消除的误差，后者也计入观测噪声。
- `python source/confirm_fashion_schedule.py summarize` 从服饰复验的 24 条终点记录计算六个新种子的配对差和区间，写入 `reproduced/fashion_confirm/`。
- `python source/plot_fashion_schedule.py` 重画服饰分类的学习率与日程对照图，生成 `figures/fashion_schedule_paths.pdf`、可编辑 SVG 和 PNG。图中先用首轮五个种子展示两种峰值的损失差如何随训练变化，再用六个新种子比较两档峰值从短日程改为长日程时的终点损失。四个终点均值直接标在图中，增量之差和配对区间在图注给出。
- `python source/check_regression.py --exact-polar` 在原有 36 条回归轨迹的每个位置用奇异值分解计算动量与完整梯度的极因子距离，写入 `results/regression_exact_polar.csv`，不覆盖原方向记录。可逐行比较 `triangle_lower` 与 `exact_polar_distance`。3456 个位置中，前者有 3240 处达到或超过 1，直接计算得到 3306 处。
- `python source/check_regression.py` 使用 NumPy 重放 36 条矩阵回归轨迹，写入 `results/regression_directions.csv`。只读已有记录也能核对正文的距离下界。在 3456 行中，有 3240 行的 `error_to_gradient` 减去 `error_to_momentum` 大于或等于 1。由反三角不等式，至少在这 3240 步中，动量和完整梯度的精确极因子之间的谱范数距离不小于 1。

要复算服饰分类中准确率和损失的关系，在 `results/fashion_schedule_confirm_runs.csv` 中选取 `lr = 0.00125` 的 12 行，按 `seed` 配对。两组终点都是第 20 000 步。`schedule_steps` 为 3600 时，学习率在第 3600 步后保持末值。为 20000 时，学习率持续变化到终点。每一行的 `validation_wrong_ce_mass` 和 `validation_correct_ce_mass` 分别把错分和认对的图像损失相加，再除以全部 6000 张图像，两列之和就是 `validation_ce`。先用长日程减短日程，再对六对结果求平均，错分图的贡献增加约 0.043，认对图的贡献减少约 0.016。图像按各自模型的预测分组。两组的平均准确率（`validation_accuracy`）均约为 89.8%。

旧版其余实验的输入、设置、训练和离线绘图命令见下文，页码与图表编号以当前报告为准。

## 独立复验版及早期实验的复算说明

## 12 月 1 日独立复验

在本仿真包的解压目录运行。回归和收敛轨迹由 NumPy 生成，绘图使用 NumPy、Matplotlib 和系统中文字体。归档数据足以复算新表、重画图 9。重训图像模型还需要 PyTorch 和原始 IDX 训练图像。

| 要核查的结果 | 命令 | 主要输出 |
| --- | --- | --- |
| 完整梯度下方向内积、方向谱范数和沿轨迹测得的上界 | `python source/check_convergence.py` | `results/convergence_steps.csv` 与 `convergence_summary.csv` |
| 五档与十七档学习率各自选中的配置，在同一批新种子上谁的终点风险更低 | `python source/regression_grid_check.py` | `results/regression_grid_runs.csv` 与 `regression_grid_summary.csv` |
| 服饰分类中六个新种子的日程差中差 | `python source/confirm_fashion_schedule.py summarize` | 读取 `results/fashion_schedule_confirm_runs.csv`，将复算的 `fashion_schedule_confirm_pairs.csv` 和 `fashion_schedule_confirm_summary.csv` 写入 `reproduced/fashion_confirm/`。归档的同名表在 `results/` |
| 服饰分类的原五个种子和六个新种子 | `python source/plot_fashion_schedule.py` | `figures/fashion_schedule_paths.pdf`、可编辑 SVG 和 PNG |

**回归。** 三种方法共享开发种子、三个输入协方差条件数、96 步预算和相同的学习率候选。17 档保留原来的 5 档，每段对数区间四等分。读取 `regression_grid_runs.csv` 时用 `phase=development` 选参，`phase=confirmation` 只用于评价。每个新种子内的三个条件数相关。主风险比先在同一种子内对三种条件的对数比值取均值，再对 24 个种子求均值和双侧 95% t 区间，最后取指数。两套网格选中相同档位时，共用同一条确认轨迹。

**服饰分类。** 预先固定六个新训练种子 621201–621206、峰值 0.00125 和 0.0025、两条日程及 20,000 步预算。沿用原划分，每个种子的四次训练共享初始权重和全部批次，终点使用相同的 6,000 张验证图。冻结的主指标是长日程的“小档减大档”减去保持末值日程的“小档减大档”，旧观察预期负值。单一档位的绝对变化作为次要指标单独报告。全部区间在相应组内按种子配对。重新训练时按下方输入文件清单准备 `preparation/coursework_completion_20261112/data/` 中 Fashion-MNIST 的两个训练 IDX 压缩包，保留仿真包中的固定划分。运行以下命令会在 `reproduced/fashion_confirm/` 生成完整的 24 条端点记录、六个种子的配对差与汇总。程序只读取训练 IDX 和固定训练/验证划分。

```sh
python source/confirm_fashion_schedule.py run
```

## 11 月 30 日版及早期实验的复算说明

## 本版正文的复算入口

这次修订沿用已有训练记录。正文聚焦 Muon 的收敛条件、更新方向、学习率日程和检查成本，完整博弈推导与时机比较见附录 C。所有带区间的图表都以各自实验的种子为配对单位。

- `python source/plot_fashion_schedule.py` 从 `results/fashion_schedule_trajectory.csv` 重绘服饰分类的两幅配对图。左图追踪验证交叉熵的两档学习率差，右图比较 20,000 步时改变日程引起的差中差。可编辑图与打印图在 `figures/fashion_schedule_paths.svg` 和同名 PDF。
- `python source/equal_time_checks.py` 从两组各 96 次记录复算等步数和限时的检查收益。正文表格以千分之一个验证交叉熵单位呈现，CSV 保留原单位。表内取零检查损失减去三种检查时机按冻结概率加权的损失。
- `python source/check_regression.py` 重放 3456 次回归更新，导出 `results/regression_directions.csv` 中的完整训练损失（更新前、更新后）、方向内积及误差，可分别统计无穷小步与实际原定步长是否下降。
- 回归分叉和预算效应的复算见下文的 `fork_effect_scales`、`horizon_effects` 段落。正文和附录所引图表以此版排版为准；早期记录的页号及图号属于当时相应的报告。

## 本版的三个对照

从本仿真包的解压目录运行。归档表和绘图都可离线复算。重训图像模型所需的原始 IDX 和软件环境见下文，图件使用 Matplotlib 3.11.2 导出。

| 问题 | 按现有原始记录复算 | 输出 |
| --- | --- | --- |
| 换掉一步方向，终点相对原路径还差多少？ | `python source/fork_effect_scales.py` | `results/fork_effect_scales_seeds.csv` 与 `fork_effect_scales_summary.csv` |
| 同样走两万步，早些降到小步长和把日程拉长有何差别？ | `python source/fashion_schedule_trajectory.py summarize --output results`，然后 `python source/plot_fashion_schedule.py` | `results/fashion_schedule_{trajectory,summary,contrasts}.csv`（依次为原始记录、逐点汇总、种子内对照）及 `figures/fashion_schedule_paths.{pdf,svg,png}` |
| 把检查的用时也计入相同预算，最终损失还能改善吗？ | `python source/equal_time_checks.py` | `results/equal_time_check_{runs,pairs,summary}.csv`（依次为96次实测、各训练种子的配对与留一结果、场景汇总） |

**服饰分类的日程对照。** 预先固定 5 个确认种子（412201–412205）、2 个隐藏层峰值学习率（0.00125、0.0025）和 2 条日程。两种设置都训练 20,000 步。一种在 3,600 步走完原有的预热与余弦衰减，随后保持 0.1 倍率，模型、优化器和抽样状态都从第 3,600 步接着走。另一种把完整日程铺到 20,000 步。共同倍率也用于其他参数更新和每步权重衰减。同一种子的四条轨迹读取相同的 20,000 个训练批次。20 条轨迹中，10 条长日程回放既有 20,000 步训练，另 10 条先回放短日程，再向后多训 16,400 步。每次回放在原来的短或长终点核对验证交叉熵、准确率和批次指纹。观察点事先固定在初始和第 1,000、2,000、3,600、6,000、10,000、15,000、20,000 步。每次评估使用同一组 6,000 张训练图与全部 6,000 张验证图。训练图在原训练划分内以独立 PCG64 随机种子 20261130 无放回抽取，与验证图按原始索引不重合。复验没有读取官方测试图，也没有用观察点挑选配方。区间针对固定划分下这五个配对训练种子，均为逐项 95% t 区间。各误判图的交叉熵之和除以全部验证图数，记作 `validation_wrong_ce_mass`，它与正确分类部分相加等于整体验证交叉熵。

**同机限时检查。** 采用已冻结的早、中、晚概率、原先各数据集的六个留出种子和两种优化器。每对的四组从同一初值和同一批次序列开始，每条轨迹单独运行。按旧版各情景晚期检查组 1,200 步用时中位数的 1.5 倍向上取整至 0.01 秒确定时限。MNIST 的 AdamW、Muon 时限分别为 0.50、0.86 秒，Fashion-MNIST 分别为 0.52、0.89 秒。所有组均采用原有按步数的学习率与衰减日程。额外检查只安排在前 1,200 步，以后所有组均执行常规更新。每次训练按相同的计时范围连续运行，满时后完成正在进行的这一步。训练计入抽批、优化器、检查及循环开销，输入准备和末点验证另计。冻结策略的期望损失和步数分别用三种实测安排按原概率加权。主对照取零检查减冻结策略的验证交叉熵，每个情景取六对数据估计均值和逐项 95% t 区间，另对四个情景的检验作 Holm 校正。固定步数和固定时间的估计对应不同的停止位置。各组运行次序已平衡和轮换，实测停表步数仍会随机器负载波动。

**单步分叉的分母。** 回放沿用已有的 108 个分叉。逐分叉在同一时刻比较原路径和替换路径，分别计算损失与总体超额风险的绝对差、相对当时原值的差。先在每个种子的九个条件数组合与分叉位置组合上平均，再报告 12 个种子的中位数及四分位区间。同一观察时点还保留原报告按分叉前原值归一化的结果。两种分母针对不同问题。包内另给基于几何均值比的敏感性分析和终点的分叉位置、条件数分组结果。

### 重新训练

```sh
python source/fetch_image_inputs.py
python source/equal_time_checks.py --train
python source/fashion_schedule_trajectory.py run
python source/plot_fashion_schedule.py --input reproduced/fashion_schedule/fashion_schedule_trajectory.csv --figures reproduced/fashion_schedule/figures
```

限时训练串行单独运行，以本机速度为准。以上两项训练分别写入 `reproduced/equal_time_checks` 和 `reproduced/fashion_schedule`。短日程延续与长日程回放会检验相应历史终点。如果换用其他平台导致初始化或数值轨迹不同，先在该环境产生短、长日程参考记录，再把包含两份服饰确认 CSV 的目录传给 `fashion_schedule_trajectory.py --reference`。下文保留上轮 136 次训练及更早实验的复算入口。

## 三项补充对照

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

## 先前实验的复算方法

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


## 原有训练与分析

保留解压后的两个目录，用 Python 3.12 和 CPU 运行。各项拓展的观测表和源程序在 `拓展实验_矩阵与预算/`，共享的优化器及数据在 `preparation/`。先执行 `python -m pip install -r requirements.txt`。绘制中文图需 Microsoft YaHei、Noto Sans CJK SC 或 SimHei，绘图输出为 600 dpi PNG 和可编辑 SVG。以下命令均从本说明所在目录执行。

| 问题 | 复算观测或训练 | 复画（可直接使用归档观测） |
|---|---|---|
| 同一函数换基后是否保持训练轨迹？ | `python 拓展实验_矩阵与预算/rotation/run_rotation.py` | `python 拓展实验_矩阵与预算/rotation/plot_rotation.py` |
| 停止时刻不确定，会如何影响优化器比较？ | `python 拓展实验_矩阵与预算/anytime/run_anytime.py` | `python 拓展实验_矩阵与预算/anytime/plot_anytime.py` |
| 在相同的下一个字符上逐步缩短上文，结果如何？ | `python 拓展实验_矩阵与预算/context/run_context.py` | `python 拓展实验_矩阵与预算/context/plot_context.py` |
| 训练者获得不完全领域信息时，应怎样分配预算？ | `python 拓展实验_矩阵与预算/information/experiment.py` | `python 拓展实验_矩阵与预算/information/plot_information.py` |

各实验目录附有设计说明。矩阵问题从固定种子生成；停止时刻实验提供验证划分、配方和损失记录；字符实验提供语料出处和训练结果；信息博弈在归档的训练端点上求解线性规划和固定策略复验。上文消融支持按种子续跑，若需全部重新训练，请在解压副本中将已有的 `context/results.csv` 移开再运行。

原报告的二次问题仿真、七策略预算博弈与镜像算法仍可独立复算。先进入 `preparation` 后按该目录中的 `原仿真说明.md` 执行四条命令。仓内文本记录了原始输入和各结果表对应的正文数字。


## 任务与实验版

以下命令从解压目录执行。在读取 54,000 例训练集、6,000 例验证集的原有划分后，预热实验重新训练两种优化器，每项任务六个种子，各比较两种日程。类别错误诊断从同一轮训练的原预热条件读取终点混淆矩阵。字符计数实验则仅在训练段拟合字符频数，在原 Transformer 的相同验证目标上比较预测。

| 复现内容 | 命令 |
|---|---|
| 20 个真实图像及验证位置 | `python 拓展实验_矩阵与预算/task_examples/plot_examples.py` |
| 训练 48 个配对条件并保存验证损失及混淆矩阵 | `python 拓展实验_矩阵与预算/warmup/run_warmup.py` |
| 预热日程和损失差图 | `python 拓展实验_矩阵与预算/warmup/plot_warmup.py` |
| 保持相同步长集合、仅互换早晚两个区段的顺序对照 | `python 拓展实验_矩阵与预算/warmup/run_exchange.py` |
| 按类别比较判断错误 | `python 拓展实验_矩阵与预算/task_examples/plot_class_errors.py` |
| 对 4,096 个固定目标计算字符频数基线 | `python 拓展实验_矩阵与预算/character_counts/run_counts.py` |

冻结划分、训练脚本、逐种子观测表和设计说明随包提供。重新训练需要先补齐原始图像、标签或字符文本。各训练种子内的两种优化器共享初值与样本次序。预热实验包含原条件复跑、缩短预热、交换两个区段三种日程，每种 24 次，共 72 条训练。使用已附的观测表绘图时可以跳过训练。交换对照执行前需保留原日程的观测表。

## 本版数值实验和报告图

在解压目录运行 `python source/course_evidence.py`，需要 NumPy、Matplotlib 和系统中文字体。脚本计算 16 组确定性极因子对照，读取原始验证记录，保存两张可核对的 CSV，并在 figures 中生成与最终报告一致的三幅图（PDF、SVG、PNG）。无需神经网络训练。

## 直接检查命题 2

在解压目录执行下列命令。前两项只需 Python 和 NumPy，绘图还需 Matplotlib 和中文字体。

1. `python source/check_convergence.py` 计算四档训练预算下的 12 条矩阵轨迹。表中的最小值只取更新前的梯度（t = 0 至 T−1）。逐步误差和各预算的汇总在 results/convergence_steps.csv 和 results/convergence_summary.csv。
2. `python source/check_regression.py` 复用 rotation 的数据生成器和更新代码，按归档学习率和种子重放 36 条轨迹。程序检查第 96 步的总体超额风险，保存每一步相对于动量及完整训练梯度的方向误差至 results/regression_directions.csv。
3. `python source/plot_checks.py` 重画回归方向诊断与分类错误图。停止步数对比图（含第 250 至 450 步的局部图）由 `python source/course_evidence.py` 生成。

矩阵模拟和报告数值复核可在 CPU 上离线运行。重新训练图像模型时，按 拓展实验_矩阵与预算/anytime/training_inputs.txt 中的相对路径补齐训练图像和标签（以 preparation 为根）；Fashion-MNIST 数据来源见 preparation/coursework_completion_20261112/data/DATA_SOURCE.md，MNIST 获取脚本见 preparation/supplement_plan_20261115/source/prepare_mnist.py。字符训练需要按 preparation/experiments/data/provenance.json 的来源取得原始语料，保存为 preparation/experiments/data/tinyshakespeare.txt。

## 矩阵回归的动量与步长对照

在解压目录运行 `python source/momentum_steps.py`（Python、NumPy、Matplotlib 和中文字体）。程序用固定种子生成样本，核对原配方的 36 个终点，并将 3420 次等长试走与 108 对独立训练结果分别写入 results/momentum_trials.csv 和 results/momentum_endpoints.csv。figures/ 下生成两幅图的 PDF、SVG 和 PNG。

## 单步精确线搜索与等额调参后的回归终点

从解压目录依次运行以下命令。两项实验使用固定种子生成数据，在 CPU 上运行，不用下载数据。本次核对环境为 Python 3.12、NumPy 2.3.5、Matplotlib 3.11.2；旧训练脚本的原始依赖版本见 requirements.txt。

```sh
python source/direction_linesearch.py
python source/tuned_regression.py
```

第一项读取 results/momentum_trials.csv 并重放 36 条矩阵回归轨迹。第 2 至 96 步分别对两种矩阵方向求最优非负步长，逐步代回 768 个训练样本。results/direction_linesearch_steps.csv 保存每步的斜率、曲率、两个步长下的完整训练损失等。results/direction_linesearch_summary.csv 按时段和条件数汇总；绝对损失差不超过 1e-14 记为持平。

第二项在协方差主轴坐标下比较 AdamW、系数 0.95 的 Nesterov 动量 Muon 和系数为 0 的矩阵更新。开发种子 391001 至 391003，每种配置在 5 个学习率、3 个条件数下各训练 96 步。每种配置只锁定一个跨条件数的学习率。确认种子 493001 至 493012，每个种子都用于全部三个条件数。开发准则为终点总体超额风险与起点风险之比的平均值。确认阶段记录的是第 96 步的总体超额风险。条件数、种子和方法分别对应 condition、seed、method。三个输出表（results/tuned_development.csv、tuned_confirmation.csv、tuned_summary.csv）分别保留 135 个开发结果、108 个确认结果和分组汇总；汇总表中的风险未乘报告里便于显示的 10⁴。
