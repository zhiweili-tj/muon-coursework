# Muon 的矩阵更新与动量系数选择

在学习率峰值为 0.1 的矩阵回归实验中，第 2 步等长试走的 36 次比较有 27 次沿动量方向降得更多，但按同一日程从头训练 96 步后，36 对模型中都是零动量组的训练损失更低。第 4.1 节用图 4 比较两种单步试走。第 4.2 节用图 5 和表 2 追踪只换一次方向后的损失变化，再检验单步试走能否选出适合全程训练的动量系数。第 4.3 节比较终点预测风险，图 6 中各组共用峰值，表 3、表 4 中各组分别选峰值。

第 4.4 节用图像分类检验缩短试训对峰值选择的影响。主文第 14 页讨论语言模型，补充研究第 4 节列出小型 Transformer 采用混合更新和纯 AdamW 时的字符预测结果（表 S4）。

[按实验查图表和命令](docs/figures-and-tables.md) · [从头训练模型](docs/training.md) · [早期实验说明](docs/archive/README.md)

## 只读已有记录，核对正文的主要结果

下载并解压本仓库，或解压论文 PDF 所附的 `simulation.zip`，在含有本文件的目录打开终端。以下命令只用 Python 标准库，无需另装依赖。它读取现有记录，不训练模型，也不改写文件。

```sh
python check_discussion.py
```

[核对脚本](check_discussion.py)按种子和条件数配对，用第 2 步的试走结果选出动量系数，再查该系数从头训练至第 96 步的损失。与始终用零动量相比，等长试走和两方向各取最佳非负步长这两种选法的平均终点损失分别高 21.51% 和 26.31%，始终用 0.95 时高 29.98%。这项探索性比较只用已有记录事后复算，未在第 2 步切换系数，也未计入试走成本。

脚本还逐一检查第 17 至 32 步的两种选择。共用峰值 0.1 时，每一步的 36 对都选中零动量，与直接选择零动量的结果相同。第 95 步，种子 392003、条件数 64 的一对又会选中动量。图 6 中其他峰值的终点数据无法说明推迟试走能否得到相同结果。

只换一步的实验另按换向时点配成 108 对。图 5 每列画出 108 个点。计算列下的标注值时，先在每个种子内平均九对模型的相对差，再取 12 个均值的中位数。调低共用峰值时，脚本用调低后的风险减去调低前的值，并检验只缩短步长、保留原更新矩阵时的距离差上界。第 4.3 节还按终点风险变化的绝对值，比较两组在不同区间内的敏感程度。表 3 的主要比较用 24 个确认种子，脚本从逐次记录复算选中的峰值、超额风险比与总预测损失比。表 4 另用一批确认种子。

图像分类按小峰值 0.00125 减大峰值 0.0025 计算交叉熵差。选参看验证集，正式训练看测试集。图 8 另用验证集追踪同一日程内两组的排名。脚本把第 2000 步到第 3600 步的验证交叉熵变化分解为分类正确与错分两部分，核对各自的变化方向。各项计算及字符预测的复核方法见[复现指南](docs/figures-and-tables.md)。

第 4.1 节还比较了按各训练集最低损失校正后的降幅。安装 NumPy 2.3.5 后，可在当前目录运行 [check_projection.py](check_projection.py)。脚本沿用原抽样规则，核对全部 36 组初始损失，用正交投影求解，不运行优化器。详见[图 4 的复算说明](docs/figures-and-tables.md)。

    python check_projection.py

## 用已有数据重绘正文和补充研究的插图

使用 Python 3.12，在本目录执行以下命令。第一条安装绘图依赖，第二条从原始记录重绘正文图 1–8 和补充研究图 S1–S4。单独重绘时，在命令末尾列出图号，如 `python source/redraw.py 4 5 S2`。

```sh
python -m pip install -r requirements-figures.txt
python source/redraw.py
```

`reproduced/figures/` 中会生成 17 个独立图件，每个都有 PDF、SVG 和 600 dpi PNG。图 4、S2、S3 各分为 a、b 两幅，图 6 按条件数 1、16、64 分为三幅。另有两份可编辑的 PowerPoint 图源和对应的矢量 PDF，分别是[三种实验设计](figures/experiment-design.pptx)和[图 5 的配对交叉表](figures/fork-pairs.pptx)。程序重绘图 5 时重新统计 108 对模型，核对表格后复制交叉表。全量重绘还会复制实验设计图。

[绘图程序](source/paperplots/)按原始数据核对条件、分组与汇总值。论文图在 macOS 上使用苹方和 Helvetica Neue，PDF 中已嵌入相应字形。已有缓存的 Tectonic 可离线排印苹方，未安装 Tectonic 时采用华文黑体。Windows 可用微软雅黑和 Arial，Linux 可用文泉驿正黑和 DejaVu Sans。其他 TrueType 字体可用环境变量 `MUON_CN`、`MUON_RN`、`MUON_RB` 指定中文常规、西文常规和西文中等字重的字体路径。字体集可在路径末尾附加 # 和索引。换用字体后，文字宽度可能变化。

## 重算矩阵回归，汇总图像实验

请使用 **Python 3.12** 和一个新的虚拟环境。若尚未建好环境，先看 [macOS、Linux 和 Windows 安装步骤](docs/figures-and-tables.md)。绘图字体见上一节。

```sh
python -m pip install -r requirements-paper.txt
python source/reproduce.py
```

[复算程序](source/reproduce.py)会重跑矩阵回归，读取已保存的图像训练记录，生成图 1、3、5、8 的数据图和表 3、4、6 的统计结果。装好依赖后可以离线运行，不用 GPU、PyTorch 或原始图像。图件写入 `reproduced/main/figures/`，表格数据写入 `reproduced/main/results/`。再次运行只更新这两处输出。

## 按实验查原始记录

| 论文位置 | 比较内容 | 记录 |
| --- | --- | --- |
| [图 1](figures/local_descent.pdf)、[图 2](figures/polar_accuracy.pdf)、表 1 | 从起点下降速度到有限步降幅，检查极因子近似误差和收敛界的适用条件 | [解析式](source/paperplots/concepts.py) · [奇异值与降幅](results/polar_accuracy.csv) · [12 条轨迹](results/convergence_summary.csv) |
| [图 3](figures/regression_directions.pdf) | 两个极因子的距离在 3456 个位置中有 3306 处不小于 1 | [逐步距离](results/regression_exact_polar.csv) |
| [图 4a](figures/momentum_trials-a.pdf)、[图 4b](figures/momentum_trials-b.pdf) | 第 2 步等长试走选动量 27/36 次，两方向各取最佳步长后增至 32/36 次。与全程训练结果一致的分别只有 9 对和 4 对 | [等长试走](results/momentum_trials.csv) · [逐步线搜索](results/direction_linesearch_steps.csv) · [零动量轨迹](results/reverse_path_steps.csv) |
| [图 5](figures/fork_persistence.pdf)、[图 5 续](figures/fork-pairs.pdf)、表 2 | 只换一步方向，按种子汇总的训练损失相对差中位数从 13.28% 缩至 0.87% | [108 对模型](results/one_step_followup_forks.csv) · [累计降幅](results/fork_interval_changes.csv) |
| 图 6 | 共用峰值从 0.1 降到 0.03，36 对中有 30 对由 0.95 组反超 | [各组终点](results/momentum_endpoints.csv) · [开发种子的相邻峰值比较](results/regression_grid_runs.csv) |
| 表 3 | 在 17 档峰值中分别选参后，0.95 组与零动量组的超额风险比为 4.80，计入噪声后的总预测损失比为 1.157 | [两套候选学习率](results/regression_grid_summary.csv) · [两种风险](results/regression_prediction_risk.csv) |
| 表 4 | 在另外 24 个确认种子上，动量系数 0.5 组相对零动量组的超额风险高 5.87%。给两组都加回噪声损失后，总预测损失只高 0.26% | [1350 次回归](results/momentum_sweep_runs.csv) · [配对](results/momentum_sweep_pairs.csv) · [汇总](results/momentum_sweep_summary.csv) |
| 表 5、表 6、[图 7](figures/horizon_effects.pdf) | 正式训练 10 秒后，以大峰值组平均测试交叉熵为分母，手写数字和服饰分类的相对差分别为 −26.9% 和 −21.6% | [重新选参](results/repeat_peak_selection_summary.csv) · [五对计时结果](results/paired_time_rates_by_seed.csv) · [三种预算](results/horizon_effects_summary.csv) |
| [图 8](figures/fashion_schedule_paths.pdf) | 服饰分类沿同一套两万步日程训练，五对在第 2000 步都由大峰值组领先，到第 3600 步和终点都由小峰值组领先 | [验证轨迹](results/fashion_schedule_trajectory.csv) · [配对区间](results/fashion_schedule_contrasts.csv) · [另外六个种子的终点](results/fashion_schedule_confirm_runs.csv) |
| 补充研究表 S4 | 只给 1 个字符时，六对中只有一对由混合组领先。上文为 4、16 或 64 个字符时，六对都由混合组领先。但从 4 个字符增至 64 个时，只有四对由混合组降得更多 | [预设比较](拓展实验_矩阵与预算/context/DESIGN.md) · [六对种子](拓展实验_矩阵与预算/context/results.csv) · [配对差](拓展实验_矩阵与预算/context/effects.csv) |

核对损失变化时，先对齐起点。[263 次损失上升](results/matched_loss_rises.csv)以权重衰减前的损失为基准，[334 次](results/direction_linesearch_steps.csv)则从衰减后算起，范围也限于第 33 至 96 步。

图 5 和表 2 只改变一步方向。从换向当步结束到第 96 步，参照组在 108 对中都累计降得更多，却只在 30 对中反超。若从头训练并共用峰值 0.1，36 对中都是零动量组的终点训练损失和超额风险更低。此时应从[动量轨迹](results/direction_linesearch_steps.csv)和[零动量轨迹](results/reverse_path_steps.csv)各取实际采用的更新，按种子和条件数配对。

## 目录怎么用

- [source/](source/) 放复算、训练和绘图脚本。[results/](results/) 保存逐次记录和汇总值。[figures/](figures/) 可直接查看正文和补充研究的图件。
- [preparation/](preparation/) 保存数据划分、早期训练实现和步长检查的记录。[拓展实验_矩阵与预算/](拓展实验_矩阵与预算/) 包含矩阵回归、字符预测等实验。复算和重训脚本会读取其中的文件，请保留原路径。
- [复现指南](docs/figures-and-tables.md) 覆盖正文的 8 张图和 6 张表，以及 PDF 附件 `support.pdf` 的 4 张图和 4 张表。指南另列预热阶段对调两段步长的补充对照，区分前 1200 步的沿途均值与最后一步的结果。图像重训与正文复算使用不同版本的 NumPy，两个环境请分开安装。

本仓库与课程论文定稿所附的仿真包使用相同的代码、配置和实验记录。六档动量系数的比较见[实验脚本](source/momentum_sweep.py)和[结果汇总](results/momentum_sweep_summary.csv)。
