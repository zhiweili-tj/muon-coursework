# Muon 的矩阵更新与步长选择

**如果只换一步方向就能让损失降得更多，这份领先能保持到训练结束吗？** 论文先在矩阵回归中追踪这一步的影响，再比较两种方法各自选好学习率后的预测效果。图像分类保留动量，检验缩短试训会不会选错学习率。

[按论文页码查图表和命令](docs/figures-and-tables.md) · [从头训练模型](docs/training.md) · [早期实验说明](docs/archive/README.md)

## 复现正文的 4 张图和 2 张表

下载并解压整个仓库，在含有本文件的目录打开终端。请使用 **Python 3.12** 和一个新的虚拟环境。若尚未建好环境，先看 [macOS、Linux 和 Windows 安装步骤](docs/figures-and-tables.md)。绘图需要中文字体，如微软雅黑、冬青黑体或 Noto Sans CJK SC。

```sh
python -m pip install -r requirements-paper.txt
python source/reproduce.py
```

[复算程序](source/reproduce.py)会重跑矩阵回归，读取已保存的图像训练记录。装好依赖后可以离线运行，不用 GPU、PyTorch 或原始图像。图件写入 `reproduced/main/figures/`，表格数据写入 `reproduced/main/results/`。再次运行只更新这两处输出。

**只想核对结果，可以直接点下表的图号和表号。** 例如，第 5 页表 1 的 4.80 倍指超额风险之比。把不可消除的噪声加回去，总预测损失之比是 1.157。

| 论文位置 | 核对什么 | 对应数据 |
| --- | --- | --- |
| 第 2 页 [图 1](figures/local_descent.png) | 起点下降最快的方向，沿途最低点也更低吗？ | [二次函数的解析式](source/plot_local_descent.py) |
| 第 3 页 [图 2](figures/regression_directions.png) | 两个极因子的距离在 3456 个位置中有 3306 处不小于 1 | [逐步距离](results/regression_exact_polar.csv) |
| 第 4 页 [图 3](figures/fork_persistence.png) | 只换一步，训练损失的相对差中位数从 13.28% 缩至 0.87% | [108 对模型的记录](results/one_step_followup_forks.csv) |
| 第 5 页 [表 1](results/regression_grid_summary.csv) | 17 档分别选参后，有动量组与无动量组的超额风险比为 4.80 | [两种风险的计算结果](results/regression_prediction_risk.csv) |
| 第 5 页 [表 2](results/paired_time_rates_summary.csv) | 同样训练 10 秒，小峰值下两项任务的平均测试交叉熵分别低 26.9% 和 21.6% | [五对种子的结果](results/paired_time_rates_by_seed.csv) |
| 第 6 页 [图 4](figures/fashion_schedule_paths.png) | 服饰分类中，短日程在第 3600 步结束衰减，两组都继续训练到第 20000 步 | [训练曲线](results/fashion_schedule_trajectory.csv) · [另六个种子的终点](results/fashion_schedule_confirm_runs.csv) |

## 目录怎么用

- [source/](source/) 放复算、训练和绘图脚本。[results/](results/) 保存逐次记录和汇总值。[figures/](figures/) 可直接下载正文图件和图 B4。
- [preparation/](preparation/) 保存数据划分、早期训练实现和附录 C 的记录。[拓展实验_矩阵与预算/](拓展实验_矩阵与预算/) 包含矩阵回归、字符预测等实验。正文脚本也会读取这两个目录，请保留原路径。
- [复现指南](docs/figures-and-tables.md) 覆盖定稿的 12 张图和 8 张表。图像重训与正文复算使用不同版本的 NumPy，两个环境请分开安装。

论文 PDF 附件中的 `simulation.zip` 对应 [提交 6cac0d1](https://github.com/zhiweili-tj/muon-coursework/tree/6cac0d18f9282910b9d1e7efac27d291503202f7)。本页的统一复算命令需要使用当前分支。
