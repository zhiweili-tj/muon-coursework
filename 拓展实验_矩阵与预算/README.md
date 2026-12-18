# 矩阵回归、学习率日程与字符预测

[返回仓库首页](../README.md) · [定稿的复算命令](../docs/figures-and-tables.md) · [训练准备](../docs/training.md)

## 定稿用到的实验

| 论文位置 | 这个目录的作用 | 设计与记录 |
| --- | --- | --- |
| 第 3 至 5 页、图 B3 | 为正文的矩阵回归提供数据生成器与参考终点，比较旋转前后的训练路径 | [实验设计](rotation/README.md) · [实现](rotation/run_rotation.py) · [终点](rotation/endpoints.csv) · [图 B3](rotation/rotation.pdf) |
| 第 15 页步长次序对照 | 取 3600 步日程的前 1200 步，对调两个区段 | [设计](warmup/EXCHANGE.md) · [原始曲线](warmup/exchange_curves.csv) · [汇总](warmup/exchange_effects.csv) |
| 第 15 页字符预测 | 在同一批 4096 个验证位置上改变可见上文长度，比较六对模型 | [设计](context/DESIGN.md) · [逐种子结果](context/results.csv) · [配对差](context/effects.csv) · [训练脚本](context/run_context.py) |

## 其他对照及早期实验

部分脚本仍需读取这些目录中的记录，请一并保留。

- [随训练步数变化的验证损失](anytime/DESIGN.md)和[逐种子曲线](anytime/records/curves.csv)用于分析不同停止时点的表现。
- [图像样本与类别错误](task_examples/DESIGN.md)配有[样本编号](task_examples/example_indices.csv)和[混淆矩阵](warmup/confusion.csv)。
- [预热长度](warmup/DESIGN.md)与[交换步长次序](warmup/EXCHANGE.md)改变的条件不同。后者保留了每个步长。
- [字符计数基线](character_counts/DESIGN.md)在相同验证目标上统计相邻字符，见[对照结果](character_counts/comparison.csv)。
- [检查时机与任务提示](information/DESIGN.md)比较提示准确率变化时各策略的表现，见[评分记录](information/scores.csv)。
