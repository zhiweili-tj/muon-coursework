# 原始实验与扩展

[早期实验目录](README.md) · [查看定稿图表](../figures-and-tables.md)

> 以下为早期记录。图表编号和“本版”指当时的稿件，命令从仓库根目录执行。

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
