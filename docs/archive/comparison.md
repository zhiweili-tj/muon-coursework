# 11 月 30 日的三项对照

[早期实验目录](README.md) · [查看定稿图表](../figures-and-tables.md)

> 以下为早期记录。图表编号和“本版”指当时的稿件，命令从仓库根目录执行。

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
