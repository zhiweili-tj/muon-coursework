# Fashion-MNIST 数据与校验值

复算论文图表只需仓库里的训练记录。重训时请从仓库根目录运行 `python source/fetch_image_inputs.py`。这个[下载脚本](../../../source/fetch_image_inputs.py)读取[文件清单](../../../results/image_boundary_inputs.csv)，将以下四个压缩文件保存到本目录。点击表中的文件名也可以从作者仓库下载。

## 2026 年 11 月 12 日的完整性核查记录

当时核对了压缩包的 MD5、gzip CRC、IDX 类型、图像尺寸、样本数和标签范围。下表保留当时的结果。当前下载脚本检查字节数与 MD5。

| 文件 | 官方MD5＝实测MD5 | 压缩字节数 | IDX magic | 验证内容 |
|---|---|---:|---:|---|
| [train-images-idx3-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz) | 8d4fb7e6c68d591d4c3dfef9ec88bf0d | 26,421,880 | 2051 | 60,000 × 28 × 28，uint8 |
| [train-labels-idx1-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz) | 25c81989df183df01b3e8a0aad5dffbe | 29,515 | 2049 | 60,000 个标签，0–9；每类 6,000 |
| [t10k-images-idx3-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz) | bef4ecab320f06d8554ea6380940ec79 | 4,422,102 | 2051 | 10,000 × 28 × 28，uint8 |
| [t10k-labels-idx1-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz) | bb300cfdad3c16e7a12a480ee83cd310 | 5,148 | 2049 | 10,000 个标签，0–9；每类 1,000 |

官方训练集有 60000 张图。论文使用仓库中的[固定划分](../results/split_indices.npz)，其中 54000 张用于训练，6000 张用于验证。另有 10000 张官方测试图用于最终评价。所有优化器使用相同的划分。

[原始论文](https://arxiv.org/abs/1708.07747) · [作者仓库与 MD5](https://github.com/zalandoresearch/fashion-mnist#get-the-data) · [MIT 许可证](LICENSE_Fashion-MNIST.txt) · [重训步骤](../../../docs/training.md)
