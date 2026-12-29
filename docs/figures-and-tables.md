# 按实验复现论文图表

[返回首页](../README.md) · [重训图像和字符模型](training.md) · [早期版本](archive/README.md)

正文按图 1–8 和表 1–6 编号，PDF 附件 `support.pdf` 中的补充研究按图 S1–S4 和表 S1–S4 编号。所有命令均在 `simulation.zip` 解压后的根目录执行。

**只核对已有结果**时，运行 `python check_discussion.py`。[核对脚本](../check_discussion.py)只用 Python 标准库，读取回归轨迹、图像分类和字符预测记录，不训练模型，也不改写文件。图 4 之后的正交投影分析另用 [check_projection.py](../check_projection.py)，仅需 NumPy 2.3.5。

**只重绘插图**时，按[首页](../README.md)准备绘图依赖与字体，运行 `python source/redraw.py`。原有的单项绘图脚本保留实验阶段的画法。下表所列的重绘命令对应论文图件。

**重跑矩阵回归并汇总图像实验**时，请按下方步骤安装依赖并运行 `python source/reproduce.py`。程序生成图 1、3、5、8 的数据图和表 3、4、6 的统计结果，保存在 `reproduced/main/`。下文列出的单项命令中，有些会写回 `results/` 或 `figures/`，建议在另一个解压目录中运行。

## 准备环境

使用 Python 3.12。下面两种方式任选一种，不用激活环境。后续示例中的 `python` 指所选环境的解释器。

**macOS 或 Linux**

```sh
python3.12 -m venv .venv-paper
.venv-paper/bin/python -m pip install -r requirements-paper.txt
.venv-paper/bin/python source/reproduce.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv-paper
.\.venv-paper\Scripts\python.exe -m pip install -r requirements-paper.txt
.\.venv-paper\Scripts\python.exe source/reproduce.py
```

[正文依赖](../requirements-paper.txt) 包括 NumPy 2.3.5、Matplotlib 3.11.2 和 SciPy 1.18.1。首次运行可能要等 Matplotlib 扫描字体。论文图件另使用 ReportLab、pypdfium2 和 Pillow，中文字体见首页。不同系统的字形与间距可能略有差别。补充研究表 S3 要用 PyTorch 核对抽样序列，请切到[训练环境](training.md)。

表 6 和表 S1 的原始统计环境使用 SciPy 1.13.0。正文环境使用新版 SciPy，复算时个别置信区间端点可能在浮点数末位略有差别，按论文精度取整后相同。

## 正文图表和原始记录

`source/redraw.py` 将数据图写入 `reproduced/figures/`，每个图件都有 PDF、PNG 和 SVG。表格的链接指向原始记录和汇总值。下表中带 `summarize` 参数的命令只汇总已有训练记录。

| 位置 | 单项命令 | 对照文件 |
| --- | --- | --- |
| 图 1 | `python source/redraw.py 1` | [local_descent.pdf](../figures/local_descent.pdf) |
| 图 2 | `python source/redraw.py 2` | [polar_accuracy.pdf](../figures/polar_accuracy.pdf) · [奇异值与下降量](../results/polar_accuracy.csv) |
| 表 1 | `python source/check_convergence.py` | [12 条轨迹汇总](../results/convergence_summary.csv) · [4080 步记录](../results/convergence_steps.csv) |
| 矩阵回归实验设计 | 见图源 | [可编辑 PowerPoint](../figures/experiment-design.pptx) · [矢量图](../figures/experiment-design.pdf) |
| 图 3 | `python source/redraw.py 3` | [regression_directions.pdf](../figures/regression_directions.pdf) · [两个极因子的距离](../results/regression_exact_polar.csv) |
| 图 4 | `python source/redraw.py 4` | [4a](../figures/momentum_trials-a.pdf)、[4b](../figures/momentum_trials-b.pdf) · [等长更新](../results/momentum_trials.csv) · [动量轨迹](../results/direction_linesearch_steps.csv) · [零动量轨迹](../results/reverse_path_steps.csv) |
| 图 5 | `python source/redraw.py 5` | [fork_persistence.pdf](../figures/fork_persistence.pdf) · [按种子汇总](../results/fork_effect_scales_seeds.csv) |
| 图 5（续） | 运行图 5 的命令时一并核对 | [可编辑交叉表](../figures/fork-pairs.pptx) · [矢量图](../figures/fork-pairs.pdf) |
| 表 2 | `python check_discussion.py` | [换向前分母](../results/one_step_followup_summary.csv) · [同一步分母](../results/fork_effect_scales_summary.csv) · [累计降幅](../results/fork_interval_changes.csv) |
| 图 6 | `python source/redraw.py 6` | [条件数 1](../figures/momentum_endpoints-k1.pdf)、[条件数 16](../figures/momentum_endpoints-k16.pdf)、[条件数 64](../figures/momentum_endpoints-k64.pdf) · [共用峰值时的终点](../results/momentum_endpoints.csv) |
| 表 3 | `python source/regression_grid_check.py summarize` | [两套候选学习率](../results/regression_grid_summary.csv) · [各次训练](../results/regression_grid_runs.csv) |
| 表 4 | `python source/momentum_sweep.py summarize` | [六档动量对照](../results/momentum_sweep_summary.csv) · [各次训练](../results/momentum_sweep_runs.csv) |
| 表 5 | `python source/repeat_peak_selection.py summarize` | [32 次验证记录](../results/repeat_peak_selection_runs.csv) · [所选峰值](../results/repeat_peak_selection_summary.csv) |
| 表 6 | `python source/summarize_paired_time_rates.py` | [五对结果](../results/paired_time_rates_by_seed.csv) · [均值和区间](../results/paired_time_rates_summary.csv) |
| 图 7 | `python source/redraw.py 7` | [horizon_effects.pdf](../figures/horizon_effects.pdf) · [三个预算下的配对差](../results/horizon_effects_summary.csv) |
| 图 8 | `python source/redraw.py 8` | [fashion_schedule_paths.pdf](../figures/fashion_schedule_paths.pdf) · [验证损失](../results/fashion_schedule_trajectory.csv) |

## 方向误差与收敛界

表 1 使用 NumPy 2.3.5。换成 1.26.4 时，近似迭代的部分数值会变。请先核对 `method` 与 `T`，再比较 `best_nuclear`。`violations` 大于零对应论文中的星号。若只核对动量组的例子，可运行 `python check_discussion.py`，或在逐步记录中筛选 `method=momentum_ns5`、`T=1024`，对照 `inner_product` 与 `nuclear`。

核对 1024 步的结果时，先筛选 `T=1024`，再按[逐步记录](../results/convergence_steps.csv)中的 `method` 分组。取 `nuclear` 的最小值，另取最后一次更新的 `next_loss`。对梯度迭代的结果为 0.01103 和 $3.63\times 10^{-5}$，对动量迭代的结果为 0.00134 和 $5.05\times 10^{-5}$。两条轨迹均不满足表 1 预设的误差条件。

## 矩阵回归

[实验设计示意图](../figures/experiment-design.pdf)区分三种更新规则。左栏在相同位置等长试走，比较当步训练损失。中栏在训练第 33、49 或 65 步只替换一步方向，保留动量缓存，继续训练到第 96 步。右栏以共用峰值的两组为例，从相同初值分别训练到终点。对应 [试走与从头训练](../source/momentum_steps.py) 和 [单步换向](../source/one_step_followup.py)。修改演示图时，在 PowerPoint 中按栏移动原生分组，整页导出为同名 PDF，再编译报告。

### 重算方向误差与单步换向的统计量

按顺序运行这四条命令，再运行表中图 3、图 5 的绘图命令。首页的复算程序已经包含这几步。

```sh
python source/check_regression.py
python source/check_regression.py --exact-polar
python source/one_step_followup.py
python source/fork_effect_scales.py
```

- **图 3** 比较五次矩阵迭代所得方向与两个极因子的距离。右图单独看两个精确极因子，阈值 1 处的占比为 3306/3456，约 95.7%。换成[训练中实际采用的方向](../results/regression_directions.csv)，计数条件为 `error_to_gradient >= 1`，共 3292 处。
- **图 5 与表 2** 使用同一批 [108 对模型](../results/one_step_followup_forks.csv)。图 5 用参照组当步的训练损失作分母。每个种子先对三种条件、三个换向时点形成的九对模型求相对差的均值，再对 12 个均值取中位数。换向当步按这个顺序得到图中标注的 13.28%，若直接对 108 个散点取中位数则为 12.00%。图中按种子汇总的中位数到第 96 步降至 0.87%。在[汇总表](../results/fork_effect_scales_summary.csv)中筛选 `stratum=all`、`level=all`、`metric=loss`，查看 `paired_gain_pct_median`。表 2 另列以[替换前损失](../results/one_step_followup_summary.csv)作分母的结果。
- **表 3** 取 `condition=all`，同一候选范围内比较两个方法，`coarse` 对应五档，`dense` 对应十七档。只复算十七档下两种 Muon 的风险比，可运行 `python source/regression_grid_check.py summarize`，结果见[两种风险尺度](../results/regression_prediction_risk.csv)。

**图 4 和图 6** 由 `python source/redraw.py 4 6` 同时绘制。若要重算图 4a 的等长试走记录和图 6 的终点，可在单独解压的目录里运行 `python source/momentum_steps.py`。图 4b 中的两条轨迹可分别用 `python source/direction_linesearch.py` 和 `python source/reverse_path_linesearch.py` 重算，再运行绘图命令。

### 两种损失上升计数的基准

执行 `python source/direction_linesearch.py` 后运行 `python source/trace_loss_rises.py`。后者用种子、条件数和步数将原始轨迹与逐步线搜索记录一一匹配。需要从头重算时，先完成上一节的四条命令。

第一种计数以衰减前的损失 $F(W)$ 为基准。在 3292 处方向误差不小于 1 的位置中，有 3001 处沿该方向走足够短的一步就能降低损失。实际衰减并更新后，其中有 263 次损失上升。[匹配表](../results/matched_loss_rises.csv)中的 262 次 `overshoot` 表示从衰减后的起点仍可沿原方向下降，但实际步长超过了下降区间。唯一的 `partial_recovery` 在种子 392004、条件数 1、第 94 步。损失从 0.006211884 变成仅衰减后的 0.006212161，矩阵更新后降至 0.006212127。

第二种计数统计[动量轨迹](../results/direction_linesearch_steps.csv)第 33 至 96 步的全部 2304 个位置。以衰减后的损失 $F(Z)$ 为基准，筛选 `momentum_scheduled_loss > loss_at_shrunken_weights`，得到 334 次损失上升。其中 194 次可以通过缩短步长避免，另 140 次的起点下降速度 $a\le 0$，沿该方向取任何正步长都不能降低损失。在这 140 个相同位置，用式（18）把当前批次方向调到相同的位移长度，再将 `batch_scheduled_loss` 与 `loss_at_shrunken_weights` 比较，140 次均有下降。核对脚本还按 `seed, condition, step` 与[等长试走记录](../results/momentum_trials.csv)中的 `loss_batch` 配对，并用式（15）独立计算这一步的损失。这里的基准是衰减后的 $F(Z)$，试走没有改变后续训练。

### 等长试走和各方向的最佳步长

- **图 4a 的分段比较。** 在[等长试走记录](../results/momentum_trials.csv)中按 `step` 筛选，统计 `loss_momentum < loss_batch`。第 2 至 8 步动量方向胜出 190/252 次，第 17 至 32 步为 0/576 次。图中按条件数分成三组，每组从上至下为种子 392001 至 392012，横向为第 2 至 96 步。第 33 步以后只有四个深色格，分别落在第 46、84、87 和 95 步。
- **把单步选择与全程训练逐对核对。** 固定峰值 0.1，按 `seed, condition, step` 将等长试走与[两方向各取最佳非负步长的结果](../results/direction_linesearch_steps.csv)配对。第 2 步等长试走选动量的 27 个位置都满足 `momentum_best_loss < batch_best_loss`，另有 5 个位置在各取最佳步长后改选动量。若用当步领先的方向选择全程的动量系数，按下文两条轨迹第 96 步的训练损失逐对核对，两种选法分别有 9/36 和 4/36 对与终点领先组一致。换到第 17 至 32 步，两种选法每一步都在 36 对中选零动量。试走沿用原动量轨迹，未将试出的步长用于后续更新。
- **起点下降更快却在走完一步后落后的 5 次反例。** 在 [3420 次等长试走](../results/direction_linesearch_steps.csv)中，分别比较两方向在起点的下降速度和走完这一步后的训练损失，均用当前批次方向减动量方向。两差同号时，起点下降更快的方向走完一步反而落后。取种子 392008、条件数 16 的第 9 步，用沿方向展开的二次函数分别计算两方向的一阶降幅和二次项即可核查。
- **图 4b 的最大相对降幅。** 在[有动量轨迹](../results/direction_linesearch_steps.csv)和[无动量轨迹](../results/reverse_path_steps.csv)中分别取第 33 至 96 步。每个位置算 `100 * (momentum_best_loss - batch_best_loss) / loss_at_shrunken_weights`，再按两类轨迹分别对 36 条轨迹的 2304 个位置取平均。当前批次方向和动量方向的平均最大相对降幅在动量轨迹上分别为 24.67% 和 5.58%，在零动量轨迹上分别为 3.29% 和 0.32%，两方向的差距相应为 19.09 和 2.97 个百分点。图 4b 在每个条件数内对 12 个种子和 64 个更新位置取平均，每条柱对应 768 个值。

### 图 4 的两条轨迹还剩多少损失可降

运行 `python check_projection.py`。按[原抽样规则](../拓展实验_矩阵与预算/rotation/run_rotation.py)恢复 36 组输入、目标与初始权重，逐一核对[第 1 步更新前的损失](../results/regression_directions.csv)。对输入矩阵 $X$ 作薄 QR 分解，令 $U$ 的列为 $X$ 列空间的一组标准正交基。预测矩阵 $XW^\top$ 的每一列都在此空间内，投影 $UU^\top Y$ 可由某个 $W$ 达到。因正交分解的两项内积为零，

$$
F(W)=\frac{\|XW^\top-UU^\top Y\|_F^2}{2Nm}
     +\underbrace{\frac{\|(I-UU^\top)Y\|_F^2}{2Nm}}_{F_{\min}}.
$$

$F_{\min}$ 随训练集而变，36 组均值为 0.003174。式（13）中的 0.0032 是在新样本上取期望得到的噪声项，不能拿来替代这 36 个最小值。

对两条轨迹都取第 33 至 96 步，逐位置用动量方向与当前批次方向的最优损失之差除以各自起点的 $F(Z)$ 或 $F(Z)-F_{\min}$，再对每类轨迹的 2304 个位置取平均。

| 轨迹 | 平均起点损失 | 平均可降低的损失 | 以全部损失为分母的差距 | 以可降低的损失为分母的差距 |
|---|---:|---:|---:|---:|
| 动量 | 0.015397 | 0.012223 | 19.09 个百分点 | 27.66 个百分点 |
| 零动量 | 0.003864 | 0.000690 | 2.97 个百分点 | 17.03 个百分点 |

改变分母只用于检查剩余下降空间的影响。图 4b 始终以 $F(Z)$ 为分母。

### 图 5 与表 2 的累计降幅和终点计数

图 5（续）的[矢量版](../figures/fork-pairs.pdf)与[可编辑表格](../figures/fork-pairs.pptx)使用同一份[跟踪记录](../results/one_step_followup_forks.csv)。运行 `python check_discussion.py` 可逐对核验四格及边际合计。每条原轨迹分别在第 33、49、65 步换向，36 条轨迹形成 108 对。比较单位由 `seed, condition, fork` 共同确定，三个换向时点共用同一条原轨迹。

训练损失较低的一组领先。相对第 16 步（`horizon=16`）对应训练第 `fork+15` 步，终点取 `step=96`。行列均按换向组、参照组排序，计数为第一行 58、26，第二行 20、4。两个时点的领先方不同的有 46 对，不能由此推算中途共反转几次。终点换向组领先的 78 对中，有 20 对在相对第 16 步落后。另有 8 对在相对第 16 步领先、第 32 步落后，合计 28 对。

换向组在相对第 16 步领先、终点落后的 26 对中，有 25 对的 `loss_branch` 在终点低于相对第 16 步。换向组在这两个时点之间有净降幅，却被降得更多的参照组反超。只比较两个时点，无法判断其间是否逐步下降。

[各对模型的累计降幅](../results/fork_interval_changes.csv)从换向当步结束时起算。按 `horizon=4` 看绝对差变化，按 `step=96` 比训练终点。第 65 步换向的模型在相对第 32 步恰好到达终点，统计同一时点时每对只计一次。从换向当步结束到终点，参照组在 108 对中都累计降得更多，但只在 30 对中反超。

在[逐对记录](../results/one_step_followup_forks.csv)中筛选 `step=96`，再分别统计 `loss_branch < loss_reference` 和 `risk_branch < risk_reference`。按训练损失和超额风险统计，换向组各有 78 对领先，其中 76 对两项都领先。图 5 的终点列和表 2 的 78 对按训练损失计。

**表 2** 的两种分母分别对应 `python source/one_step_followup.py` 和 `python source/fork_effect_scales.py` 生成的汇总表。依次运行这两条命令后，再运行 `python source/trace_loss_rises.py` 更新末行的累计降幅。若已核对过上文的损失上升计数，直接读取对应文件即可。

- **表 2 的两个分母。** 在[逐对记录](../results/one_step_followup_forks.csv)中取 `seed=392001, condition=1, fork=33, step=33`。用 `loss_reference - loss_branch` 除以同一步的 `loss_reference` 得 11.66%，改除以换向前的 `loss_before` 得 10.38%。文件中的 `loss_gain_pct` 用后一个分母。
- **换向当步与训练终点的损失绝对差。** 在[逐对记录](../results/one_step_followup_forks.csv)中按 seed、condition、fork 分组。分别在换向当步和第 96 步取两组训练损失之差的绝对值，再用后者除以前者。108 个比值都小于 1，最大约为 15.9%。图 5 的纵坐标另以参照组当步的损失作分母。
- **中途曾落后的 28 对。** 按 `seed, condition, fork` 配对，先取 `step=96` 且 `loss_branch < loss_reference` 的 78 对，再查这些配对在 `horizon=16` 或 `horizon=32` 时是否曾有 `loss_branch > loss_reference`。只在前一时点落后的有 17 对，只在后一时点落后的有 8 对，两次都落后的有 3 对。每对只计一次。这里仅统计留存的相对步，不能据此断言其余配对从未落后。

### 从头训练时共用学习率峰值

**第 96 步的训练损失。** 取 `rate=0.1`、`step=96`，按 `seed, condition` 配对，比较[零动量轨迹](../results/reverse_path_steps.csv)的 `batch_scheduled_loss` 和[动量轨迹](../results/direction_linesearch_steps.csv)的 `momentum_scheduled_loss`。36 对中都是零动量组的训练损失更低。两列要从各自的轨迹取值，在同一份文件内比较两列只能回答从同一位置试走一步的结果。

**根据第 2 步试走选择系数的事后比较。** 固定峰值 0.1，按 12 个种子和三种条件数配成 36 对模型。动量方向试走后的损失较低时取 $\beta=0.95$，当前批次方向较低时取 $\beta=0$。每对从上述两条记录中取所选系数从头训练到第 96 步的损失，再对 36 个值求算术平均。这项探索性复算没有在第 2 步实际切换系数，也没有计入试走成本。

始终用零动量、按第 2 步等长试走选择、按两个方向各取最佳非负步长的结果选择、始终用 0.95，四种选法的平均终点损失依次为 0.003283、0.003989、0.004147 和 0.004267。用后三项各自的未舍入均值除以第一项的未舍入均值再减 1，得到 +21.51%、+26.31% 和 +29.98%。

**改变选择的 5 对。** 在[第 2 步的试走记录](../results/direction_linesearch_steps.csv)中，等长时当前批次方向占优、各取最优步长后动量方向占优的配对如下。终点损失差取从头训练的动量组减去零动量组。表中倍数指动量方向达到自身最小损失所需的步长与预定步长之比，不能把它当成两条损失曲线相交的步长。

| 种子 | 条件数 | 最优步长倍数 | 终点训练损失差 |
|---|---:|---:|---:|
| 392002 | 16 | 13.57 | 0.00149521 |
| 392005 | 16 | 12.36 | 0.00088755 |
| 392005 | 64 | 13.47 | 0.00080123 |
| 392007 | 64 | 13.04 | 0.00186220 |
| 392012 | 16 | 11.58 | 0.00062486 |

这五对中，动量方向的 $a$、$b$ 均为正且小于当前批次方向的相应值。在预定步长下比较 $as-bs^2/2$，动量方向降得较少。分别比较 $a^2/(2b)$ 时结论相反。其余 31 对的选择相同，故将这 5 对的终点损失差相加再除以 36，所得 0.00015753 即两种规则所选模型的平均终点损失之差。另有 5 次等长试走在预定步长下的实际降幅排序与起点斜率排序不同，两项统计的筛选条件不同。

**第 95 步的个例。** 按种子 392003、条件数 64、峰值 0.1 和第 95 步筛选。[动量轨迹](../results/direction_linesearch_steps.csv)上等长试走后，动量方向与当前批次方向的损失分别为 0.004333 和 0.004348，各取最优步长时分别为 0.004284 和 0.004319。两种规则均选动量。另查[零动量轨迹](../results/reverse_path_steps.csv)，该组按原日程从头训练到第 95 步，损失已降至 0.003351。第 96 步两组实际损失分别为 0.004276 和 0.003358。试走的两列共用动量轨迹的起点，从头训练的两列各用自己的轨迹。

### 共用峰值与风险变化

1. 对[图 6 的终点记录](../results/momentum_endpoints.csv)按种子和条件数配对。峰值同为 0.1 时，36 对中都是零动量组的超额风险较低。降到 0.03 后，两组风险逐对都上升。32 对是零动量组的增量更大，其中 30 对被反超，另外两对仍领先。两组平均风险按 36 对模型汇总。图 6 按输入协方差条件数分栏，每栏的折线按 12 对模型分别求两组的平均风险。下方的风险比先按种子用动量组的风险除以零动量组的风险，再取 12 个比值的中位数。峰值 0.03 时，按条件数 1、16、64 的顺序，动量组在 12、10、8 对中风险更低。
2. 假设两组各自保留峰值 0.1 时算出的更新矩阵，只把步长缩至三成。对每一对模型，先将超额风险开方，得到各自到真实矩阵的加权距离。用峰值 0.1 时两组距离之和乘 0.3，得到该假设下两组距离之差的绝对值上界。峰值为 0.03 的实际训练在每步重算更新矩阵，上述 30 对中有 21 对的距离差大于这一假设路径的上界，条件数 1、16、64 下各有 10、7、4 对。这个上界无法单独判定只缩短步长时哪组领先。
3. 另查[十七档峰值的开发记录](../results/regression_grid_runs.csv)，筛选 `phase=development`，按三个种子和三种条件配成九对。对每组都用调低峰值后的终点超额风险减去调低前的值，保留增量的正负号。这里和图 6 都比较第 96 步的终点，所用种子不同。

峰值从 0.1 降至 0.07401 时，九对中有八对是 0.95 组的风险增量更大。其中三对的两组风险都上升，另外五对零动量组下降、0.95 组上升。余下一对两组都下降。合计有六对的零动量组风险下降。

按相同比例从 0.05477 降至 0.04054，八对的两组风险都上升，另一对零动量组上升、0.95 组下降。逐对核对可见，零动量组增量更大的七对恰好也是被 0.95 组反超的七对。

正文比较同等比例调低峰值时风险变化的幅度。记每组的风险增量为 $\Delta R=R_{96}(\alpha_{\rm low})-R_{96}(\alpha_{\rm high})$，先逐组取 $|\Delta R|$，再逐对比较。第一段中零动量组变化幅度较大的有 0/9 对，第二段有 7/9 对。第一段若直接比较有符号增量，零动量组有 1 对较大，该对中两组风险都在下降。

### 表 3 的预设主比较

[逐次记录](../results/regression_grid_runs.csv)中，按式（19）在开发数据上分别选峰值，再取种子 673101–673124 的确认记录。十七档选参时，$\beta=0.95$ 组选中 0.17321，零动量组选中 0.1。按种子和条件数逐对计算两组终点超额风险的对数比，先在每个种子内平均三种条件，再对 24 个均值计算配对 $t$ 区间，取指数还原。分子为动量组，分母为零动量组。

[两种损失尺度](../results/regression_prediction_risk.csv)对应同一批模型。预设的超额风险比为 4.80，95% 区间为 $[4.54,5.07]$。将每一对的分子、分母各加回 0.0032 再计算，总预测损失比为 1.157，95% 区间为 $[1.146,1.168]$。不能对汇总后的比值直接加噪声项。

### 分别选参后的六档动量对照

运行 `python check_discussion.py` 可用原始记录复核表 4 的选参、逐种子配对和区间。若要重新生成汇总表，运行 `python source/momentum_sweep.py summarize`。省略 `summarize` 会重跑全部 1350 次矩阵回归。

1. 沿用种子 391001–391003、条件数 1、16、64 及原来的 17 档峰值。对 0、0.5、0.8、0.9、0.95、0.99 各自最小化 9 个终点与起点超额风险比的算术平均数。每次训练 96 步，共 918 次。在查看新种子之前，按同一个开发指标选出正系数中最好的 0.5。
2. 用表 3 未使用的种子 784101–784124 检验各自锁定的峰值，每个种子下三种条件各配对比较六档，共 432 次。每对共用目标矩阵、初始权重、数据与批次顺序。[全部记录](../results/momentum_sweep_runs.csv)中以 `phase` 区分这两步。
3. 在每个种子、每种条件下，用该组的 `final_risk` 除以零动量组的 `final_risk`，得到超额风险比。改算总预测损失比时，先给分子、分母各加 0.0032，再相除。两项指标都先在种子内平均三种条件的对数比，再对 24 个种子计算均值和 95% 配对 $t$ 区间，最后取指数，得到几何平均比和区间。

在[逐种子配对](../results/momentum_sweep_pairs.csv)和[汇总表](../results/momentum_sweep_summary.csv)中筛选 `condition=all`、`beta=0.5`。该组和零动量组都选中峰值 0.1。相对差用未舍入的比值减 1，区间两端也各减 1。

| 指标 | 几何平均比 [逐项 95% 配对区间] | 相对差 [逐项 95% 配对区间] |
| --- | --- | --- |
| 超额风险 `excess` | 1.058713 [1.039631, 1.078145] | +5.87% [+3.96%, +7.81%] |
| 总预测损失 `prediction` | 1.002587 [1.001781, 1.003394] | +0.26% [+0.18%, +0.34%] |

表 4 用 `ratio`、`low95` 和 `high95`。另两列 `bonf_low`、`bonf_high` 在同一指标和条件下对五项与零动量的比较作 Bonferroni 校正。若改选 `condition=64`，系数 0.5 组有 11/24 对的预测损失较低。系数 0.99 选中了峰值上限 0.3，不能推断扩大范围后的排序。

## 图像分类

### 从试训选参到正式训练

表 5、表 6 和图 7、图 8a 均以小峰值 0.00125 减大峰值 0.0025，负值表示小峰值组的交叉熵较低。表 5 使用[四个新开发种子的验证结果](../results/repeat_peak_selection_runs.csv)。按 `dataset, budget, seed` 配对，取两档峰值的 `validation_ce` 之差。每项任务按两种预算分别取四个差值的平均数，对照 `small_minus_large`。这一批数据只用于选参。

图 7 采用正式训练的[五对测试结果](../results/horizon_effects_by_seed.csv)。`delta_3600` 和 `delta_20000` 对应两次从头训练，各用自己的学习率日程。`delta_time` 对应表 6，两个峰值都正式训练 10 秒，实际更新步数可以不同。核对脚本按种子检查初始权重和第一批样本，固定步数时还核对完整的批次序列。对比[服饰分类 3600 步](../results/image_boundary_fashion_steps_confirm.csv)和[两万步](../results/long_step_rates_fashion.csv)的测试结果时，选取 `method=muon`，分别按两档学习率计算 `test_accuracy` 和 `test_ce` 的五个种子均值。

表 6 从[手写数字](../results/paired_time_rates_mnist.csv)和[服饰分类](../results/paired_time_rates_fashion.csv)的计时记录读取 `test_ce`，先按种子求差，再用五个差值计算均值和双侧 95% 配对 $t$ 区间。两项任务依次为 −0.0230 [−0.0271, −0.0189] 和 −0.0930 [−0.1020, −0.0840] 纳特/图。相对差用[汇总表](../results/paired_time_rates_summary.csv)的 `mean_timed_delta` 除以 `mean_timed_large_ce`，分别为 −26.9% 和 −21.6%。计算时保留原始精度。

**服饰分类的 3600 步结果。** 固定训练步数和学习率日程，先只换种子。表 5 的四对新开发模型中，大峰值组的验证损失都较低，平均差（小峰值减大峰值）为 +0.00426 纳特/图。另取五对确认模型，仍用验证集评价，大峰值组有四对损失较低，平均差缩至 +0.00122。把同五对模型放到测试集上，大峰值组只有两对损失较低，平均差为 −0.00015。

运行 `python check_discussion.py` 可逐一核对这五对模型。脚本在[确认记录](../results/image_boundary_fashion_steps_confirm.csv)中选取 `method=muon`，在[图 8a 的轨迹](../results/fashion_schedule_trajectory.csv)中选取 `schedule_steps=3600` 且 `step=3600`，按 `seed, lr` 匹配。十份记录的初值、首批及整个批次序列的散列值和 `validation_ce` 均一致。测试交叉熵取自同一份确认记录的 `test_ce` 列。

### 图 8 的服饰分类验证损失

图 8a 追踪同一批五对模型。对[逐步记录](../results/fashion_schedule_trajectory.csv)按 `seed, schedule_steps, step` 配对，核对 `initial_hash`、`first_batch_hash` 和截至该步的 `batch_hash`，再取两档峰值的 `validation_ce` 之差。对照[配对结果](../results/fashion_schedule_contrasts.csv)时，筛选 `metric=validation_ce` 和 `contrast=small_minus_large`。以下区间均按时点分别计算。

| 两万步日程中的观察时点 | 平均验证交叉熵差 [95% 配对区间]，纳特/图 | 小峰值领先 | 大峰值领先 |
| --- | --- | --- | --- |
| 第 2000 步 | +0.00561 [0.00058, 0.01064] | 0/5 | 5/5 |
| 第 3600 步 | −0.02351 [−0.02870, −0.01832] | 5/5 | 0/5 |
| 第 20000 步 | −0.08747 [−0.10255, −0.07238] | 5/5 | 0/5 |

**长日程中的排序反转。** 在同一种子内用第 3600 步减去第 2000 步，取五个种子的算术平均。分类正确和错分的贡献分别读取 `validation_correct_ce_mass` 和 `validation_wrong_ce_mass`，两项都以全部 6000 张验证图为分母。使用未舍入值求和并逐项核对。

| 峰值 | 正确分类贡献的变化 | 错分贡献的变化 | 总交叉熵的变化（纳特/图） |
|---|---:|---:|---:|
| 0.00125 | −0.02149649 | −0.01335748 | −0.03485397 |
| 0.00250 | −0.02140516 | +0.01567521 | −0.00572995 |

五个种子下，错分贡献均在小峰值组下降、大峰值组上升。两档峰值的交叉熵差变动了 $-0.029124$ 纳特/图，其中错分部分贡献 $-0.029033$。每个种子的验证图数相同，合并各次验证中的错分记录，以平均错分贡献 $C_{\rm err}$ 和平均错误率 $p$ 计算真实类别概率的几何均值 $q=\exp(-C_{\rm err}/p)$。大峰值组的 $p$ 从 11.79% 降至 11.33%，$q$ 从 12.83% 降至 10.27%。错分图像集合可能改变，这一结果只解释总体交叉熵的变化。

**同样走到第 3600 步。** 短日程的平均差为 +0.00122，区间为 [−0.00354, 0.00598]。对每个种子用长日程的差减去短日程的差，五个结果均为负，均值 −0.02473 [−0.03042, −0.01904]，即改用长日程后大峰值组多升了 0.02473 纳特/图。原始记录对应 `contrast=rate_difference_stretched_minus_short_tail`。

**沿短日程继续训练。** 取 `schedule_steps=3600`，第 3600 步后学习率保持末值。第 3600、6000、10000、20000 步，小峰值组分别在 1、4、5、5 对中领先，五对均差依次为 +0.00122、−0.00352、−0.01418、−0.04280。对同一种子、同一峰值用第 20000 步的验证损失减去第 3600 步的值，在五个种子下，小峰值组的差值均为负，平均为 $-0.00634$，大峰值组的差值均为正，平均为 $+0.03767$。按每次验证的样本数加权，大峰值组的错分贡献增加 0.0591，正确分类贡献减少 0.0214，合计增加约 0.0377 纳特/图。

**图 8b 的六对新种子。** 用[另六个种子的终点记录](../results/fashion_schedule_confirm_runs.csv)，在每档峰值内以长日程减短日程，得到改换日程后验证损失的增量。小峰值组的增量减去大峰值组的增量，对应[汇总表](../results/fashion_schedule_confirm_summary.csv)的 `interaction`，为 −0.04192 [−0.04885, −0.03500] 纳特/图。运行 `python source/confirm_fashion_schedule.py summarize`，可在 `reproduced/fashion_confirm/` 中查看汇总。

### 补充对照 · 预热阶段两段步长的次序

两项图像任务各另取六个种子，只训练 3600 步日程的前 1200 步。[次序对照](../拓展实验_矩阵与预算/warmup/EXCHANGE.md)将第 31–90 步与第 271–330 步的系数逐项对调，使一部分大步长提前出现。运行 `python check_discussion.py` 可核对[系数表](../拓展实验_矩阵与预算/warmup/schedule.csv)与下述统计量。记 `original` 列在第 $t$ 步的系数为 $c_t$，逐步累乘 $1-0.0003c_t$，对调前后的累计衰减乘数均为 0.7454。

从[原日程](../拓展实验_矩阵与预算/warmup/curves.csv)筛选 `warmup=360`，按任务、种子、优化器和步数与[对调后的记录](../拓展实验_矩阵与预算/warmup/exchange_curves.csv)配对。每隔 50 步验证一次，先在每个种子内平均 24 次验证交叉熵，再按六个种子求平均。对调后，手写数字和服饰分类中 Muon 的沿途平均损失分别下降 0.120 和 0.104，AdamW 分别下降 0.071 和 0.046 纳特/图。

若只比较第 1200 步，先取 Muon 减 AdamW，再取对调后减原日程。[汇总表](../拓展实验_矩阵与预算/warmup/exchange_effects.csv)中 `horizon=fixed`、`contrast=change` 的两项均值和 95% 配对区间依次为 −0.00094 [−0.00715, 0.00527]、+0.00411 [−0.02088, 0.02910]。两个区间均含零，沿途平均损失的改善不能直接说明终点时两种优化器的差距也缩小。

## 补充研究第 4 节的字符预测

[实验设计](../拓展实验_矩阵与预算/context/DESIGN.md)预先指定了四档上文。主要比较是从 4 个字符增加到 64 个时两组的交叉熵降幅之差，次要比较是 64 个字符时的组间差。表 S4 还列出 1 个和 16 个字符的结果，便于观察组间差怎样随上文长度变化。

[评估程序](../拓展实验_矩阵与预算/context/run_context.py)只选一次 4096 个验证目标，按上文长度截取每个目标前的相应字符，保留它们在 64 字符窗口内的位置编号。[逐种子记录](../拓展实验_矩阵与预算/context/results.csv)保留了各组的目标数和平均损失。运行 `python check_discussion.py`，可按 `group=all`、`seed` 和 `length` 配对，核对每档均有六对，并用三个频率组的样本数和加权均值复核每行结果。区间按六个种子计算，只反映固定验证目标下的训练波动。

| 上文长度 | 纯 AdamW | 混合组 | 纯 AdamW 减混合组 [95% 配对区间]，纳特/字符 | 混合组损失较低 |
| --- | --- | --- | --- | --- |
| 1 | 3.18462 | 3.42466 | −0.24004 [−0.53124, 0.05115] | 1/6 |
| 4 | 2.26239 | 2.20586 | +0.05653 [0.02726, 0.08579] | 6/6 |
| 16 | 2.15789 | 2.07679 | +0.08110 [0.05377, 0.10842] | 6/6 |
| 64 | 2.09328 | 2.02440 | +0.06887 [0.05505, 0.08269] | 6/6 |

[汇总记录](../拓展实验_矩阵与预算/context/effects.csv)中 `group=all` 的四行 `muon_minus_adamw_L…` 采用相反的顺序。核对表 S4 时，将均值取负，区间 `[low, high]` 改为 `[−high, −low]`。预设主要比较 `context_gain_interaction_L4_L64` 则可直接读取。按每个种子的原始精度，用上表 64 字符时的组间差减去 4 字符时的组间差，等于混合组降幅减纯 AdamW 降幅。六对中有四对为正，平均 +0.01235 纳特/字符，95% 配对区间 [−0.02114, 0.04583] 包含零。

## 补充研究的图表和原始记录

| 位置 | 单项命令 | 输出或对照 |
| --- | --- | --- |
| 图 S1 | `python source/redraw.py S1` | [final_geometry.pdf](../figures/final_geometry.pdf)，直接根据解析式绘制 |
| 图 S2 | `python source/redraw.py S2` | [S2a](../figures/rotation-a.pdf)、[S2b](../figures/rotation-b.pdf) |
| 图 S3 | `python source/redraw.py S3` | [S3a](../figures/budget_comparison-a.pdf)、[S3b](../figures/budget_comparison-b.pdf) · [原机配对差](../preparation/supplement_plan_20261115/figures/source_data/figS1_selected_cross_dataset/paired_seed_differences.csv) |
| 表 S1 | `python source/summarize_image_boundary.py` | [两种优化器的首轮结果](../results/image_boundary_summary_both.csv) |
| 表 S2 | 依次执行下方两条命令 | [原种子的最坏遗憾](../preparation/budget_game_20261122/results/model_scores.csv) 和新种子的[数字](../preparation/paper_figures_20261122/fresh/mnist/runs.csv)、[服饰](../preparation/paper_figures_20261122/fresh/fashion/runs.csv)记录 |
| 表 S3 | `python source/equal_time_checks.py` | [更新次数与损失差](../results/equal_time_check_summary.csv)，需要 PyTorch 核对抽样序列 |
| 图 S4 | `python source/redraw.py S4` | [check_timing.pdf](../figures/check_timing.pdf) · [数字](../preparation/phase_budget_20261122/mnist/curves.csv) · [服饰](../preparation/phase_budget_20261122/fashion/curves.csv) |
| 表 S4 | `python check_discussion.py` | [逐种子记录](../拓展实验_矩阵与预算/context/results.csv) · [配对差](../拓展实验_矩阵与预算/context/effects.csv) |

### 换基与训练预算

[换基实验原始记录](../拓展实验_矩阵与预算/rotation/endpoints.csv)按种子和条件数配对。图 S2b 在每种条件下取 12 个种子，箱线两端是最小值和最大值。原始风险比先计算分位数，再换算到对数轴。

图 S3a 先在同一预算和种子下用 Muon 测试交叉熵减 AdamW 测试交叉熵。图 S3b 按种子用 10 秒的差值减去 3600 步的差值，再以五个差值变化计算均值和逐项 95% 配对 $t$ 区间。两个区间均含零。

**表 S1** 用首轮计时结果，正文表 6 用相同种子重新计时，两张表的数值会略有不同。

表 S1 的 M5 首轮训练次数按 results 目录下文件名以 image_boundary_ 开头的各任务记录统计。对 steps 和 time 分别合计两项任务。development 各有 16 行，confirm 分别有 40 和 20 行。图 S3 使用早期 Windows 上各优化器固定配置的另一批记录。

### 步长检查的代价与时机

表 S2 先用原种子求均衡概率，再在新种子上评价。第二条命令会读取第一条生成的 `equilibrium.csv`，新种子上的遗憾汇总保存在 `preparation/paper_figures_20261122/analysis/fresh_risk.csv`。

```sh
python preparation/budget_game_20261122/source/solve_budget_game.py
python preparation/paper_figures_20261122/source/evaluate_fresh.py
```

三次候选机会和阈值见 [slot_budget.py](../preparation/phase_budget_20261122/source/slot_budget.py)。独立均匀得分的假设只用于推导等待下一次机会的期望值。梯度秩沿用同一组阈值。

图 S4 的验证终点是第 1200 步。早期组的最后一次检查在第 400 步，均匀组的最后一次检查在第 1190 步。这里只比较同样 40 次检查安排在训练早期或均匀分布时的差别。
