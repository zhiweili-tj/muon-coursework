# Fashion-MNIST 数据来源与验证

验证完成时间：2026-11-12T14:05:55+08:00。四个文件均直接取自[官方仓库 data/fashion](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)，指定的官方原始地址前缀为：

    https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/

下载使用上述官方raw地址，以及同仓库GitHub contents API（Accept为application/vnd.github.raw+json，入口为https://api.github.com/repos/zalandoresearch/fashion-mnist/contents/data/fashion/文件名?ref=master）。raw首次断连后改用API；训练图像传输中断后再用同一官方仓库的Range请求续传，确认206状态及Content-Range起点，不将200响应拼接。只有完整MD5及IDX通过后才将.part改为正式gz。没有使用第三方镜像。

论文：Han Xiao、Kashif Rasul、Roland Vollgraf，*Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*，2017；[arXiv:1708.07747](https://arxiv.org/abs/1708.07747)（当前元数据版本v2，2017-09-15；首发2017-08-25）。本次核对元数据与官方数据说明，未声称阅读全文。

官方仓库：[zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)。仓库许可证为 [MIT](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE)，Copyright © 2017 Zalando SE；本地保留未改写的[许可证副本](LICENSE_Fashion-MNIST.txt)。

## 完整性检查

MD5与[官方 README 的 Get the Data 表](https://github.com/zalandoresearch/fashion-mnist#get-the-data)逐项相同。IDX按大端读取；检查gzip CRC、magic、数量、28×28形状、精确payload长度与标签范围/类别数量。以下全部通过，未解压成额外数据副本。

| 文件 | 官方MD5＝实测MD5 | 压缩字节数 | IDX magic | 验证内容 |
|---|---|---:|---:|---|
| [train-images-idx3-ubyte.gz](train-images-idx3-ubyte.gz) | 8d4fb7e6c68d591d4c3dfef9ec88bf0d | 26,421,880 | 2051 | 60,000 × 28 × 28，uint8 |
| [train-labels-idx1-ubyte.gz](train-labels-idx1-ubyte.gz) | 25c81989df183df01b3e8a0aad5dffbe | 29,515 | 2049 | 60,000 个标签，0–9；每类 6,000 |
| [t10k-images-idx3-ubyte.gz](t10k-images-idx3-ubyte.gz) | bef4ecab320f06d8554ea6380940ec79 | 4,422,102 | 2051 | 10,000 × 28 × 28，uint8 |
| [t10k-labels-idx1-ubyte.gz](t10k-labels-idx1-ubyte.gz) | bb300cfdad3c16e7a12a480ee83cd310 | 5,148 | 2049 | 10,000 个标签，0–9；每类 1,000 |

官方训练图像与标签数量均为60,000；测试均为10,000。图像为28×28灰度、uint8；训练每类6,000，测试每类1,000。上述测试标签检查只用于文件完整性与类别数量验证，没有训练或测试性能评估。

## 建议的本地开发划分（尚未在此脚本执行）

- 只从官方60,000训练样本中，固定分层取54,000训练、6,000验证；分层标签使用官方训练标签，split seed固定为20261112。
- 可用 sklearn.model_selection.train_test_split 对索引0…59,999设置 test_size=0.1、random_state=20261112、stratify=训练标签；预期训练每类5,400，验证每类600。执行代理应保存最终索引及实际软件版本，所有优化器和训练种子共用这一划分。
- 官方10,000测试样本保持原划分，**不用于选学习率、衰减、模型结构或checkpoint**。开发只看本地验证集；冻结配置后再按实验协议评价最终模型。
- 固定像素除以255可避免跨划分估计统计量；若采用均值/标准差归一化，只用54,000训练样本拟合。

本目录仅完成下载及格式核验，没有进行分层拆分、模型训练或模型性能评估。重跑[下载脚本](download_fashion_mnist.py)会先复核已有文件，无须重新下载通过检查的压缩文件；下载和临时文件始终位于本目录。
