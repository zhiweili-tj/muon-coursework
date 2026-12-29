# 数据划分与补充研究

[返回首页](../README.md) · [按实验复现图表](../docs/figures-and-tables.md)

目录名中的日期用于区分实验批次。部分脚本按原路径读取划分、参数和训练记录，移动文件会影响复算。图号和表号带 S 的项目见补充研究 `support.pdf`。

| 论文位置 | 这里保存了什么 |
| --- | --- |
| 图 7、图 8、表 5、表 6 和表 S1 的图像分类 | [手写数字](supplement_plan_20261115/)和[服饰分类](coursework_completion_20261112/)的输入目录、[原始训练代码](mainline_regularization_20261113/)及[共用实现](next_research_20261114/)。公开图像需[另行下载](../docs/training.md)。 |
| 图 S3 的等步数与等时限比较 | [早期 Windows 实验的逐种子配对差](supplement_plan_20261115/figures/source_data/figS1_selected_cross_dataset/paired_seed_differences.csv) |
| 补充研究表 S4 的字符预测 | [语料来源](experiments/data/provenance.json)、[模型和更新规则](final_supplement/experiments/source/)以及[逐种子记录](../拓展实验_矩阵与预算/context/results.csv) |
| 图 S4、表 S2 和表 S3 的步长检查 | [各检查规则的训练记录](phase_budget_20261122/)、[博弈求解](budget_game_20261122/)、[新种子上的验证](paper_figures_20261122/fresh/)和[等步数与等时限的比较](../results/equal_time_check_summary.csv) |

[原仿真说明](原仿真说明.md)保留了早期博弈与二次问题的推导和命令，其中的表 C1 对应补充研究的表 S2。该文件内的命令从本目录运行，定稿的复算命令统一从 `simulation.zip` 解压后的根目录运行。
