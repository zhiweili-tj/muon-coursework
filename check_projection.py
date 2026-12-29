"""第 4.1 节的训练损失下界与剩余降幅，Python 3.12、NumPy 2.3.5。

从随文 simulation.zip 或解压后的 results/ 读取两条轨迹。只按原种子恢复
固定数据，用正交投影计算最小平方损失，不迭代权重，不写入文件。
"""
import csv
from contextlib import nullcontext
from io import TextIOWrapper
from math import isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parent
PAIRS = {(seed, k) for seed in range(392001, 392013) for k in (1, 16, 64)}


def rows(archive, name):
    name = f"results/{name}.csv"
    stream = (archive / name).open("rb") if isinstance(archive, Path) else archive.open(name)
    with TextIOWrapper(stream, encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def sample(seed, condition):
    # 与 拓展实验_矩阵与预算/rotation/run_rotation.py 中 regression 的抽样顺序一致。
    rng = np.random.default_rng(seed)
    cov = np.geomspace(1, condition, 12)
    cov /= cov.mean()
    target = rng.normal(size=(8, 12)) / np.sqrt(12)
    initial = rng.normal(size=(8, 12)) * .1 / np.sqrt(12)
    x = rng.normal(size=(768, 12)) * np.sqrt(cov)
    y = x @ target.T + .08 * rng.normal(size=(768, 8))
    return x, y, initial


def floors(archive):
    minimum = {}
    for row in rows(archive, "regression_directions"):
        if int(row["step"]) != 1:
            continue
        key = int(row["seed"]), int(row["condition"])
        assert key in PAIRS and key not in minimum
        x, y, w0 = sample(*key)
        # 直接核对原始第一步之前的损失，防止随机数顺序或条件数定义改变。
        initial = np.mean((x @ w0.T - y)**2) / 2
        assert isclose(initial, float(row["loss_before"]), rel_tol=1e-12)
        assert np.linalg.matrix_rank(x) == x.shape[1]
        basis, _ = np.linalg.qr(x, mode="reduced")
        residual = y - basis @ (basis.T @ y)
        np.testing.assert_allclose(x.T @ residual, 0, atol=1e-10)
        minimum[key] = float(np.mean(residual**2) / 2)
    assert minimum.keys() == PAIRS
    assert round(mean(minimum.values()), 6) == .003174
    print(f"{len(PAIRS)} 组初始损失逐一吻合，平均最低训练损失 {mean(minimum.values()):.9f}。")
    return minimum


def compare(archive, minimum, name, title):
    values = {}
    for row in rows(archive, name):
        step = int(row["step"])
        if step < 33:
            continue
        key = int(row["seed"]), int(row["condition"])
        assert float(row["rate"]) == .1 and (key, step) not in values
        start = float(row["loss_at_shrunken_weights"])
        available = start - minimum[key]
        assert available > 0
        drops = []
        for direction in ("batch", "momentum"):
            a = float(row[direction + "_slope"])
            b = float(row[direction + "_curvature"])
            drop = start - float(row[direction + "_best_loss"])
            assert b > 0 and -1e-13 <= drop <= available + 1e-13
            assert isclose(drop, max(a, 0)**2/(2*b), abs_tol=1e-13, rel_tol=1e-11)
            drops.append(drop)
        difference = drops[0] - drops[1]
        values[key, step] = (start, available, difference/start, difference/available)
    assert values.keys() == {(key, t) for key in PAIRS for t in range(33, 97)}
    # 先在每个位置相除，然后对 36 × 64 个位置取均值。
    start, available, total_gap, adjusted_gap = map(mean, zip(*values.values()))
    print(f"{title}，{len(values)} 个位置。平均起点损失 {start:.8f}，"
          f"平均可降低的损失 {available:.8f}。")
    print(f"  当前批次方向减动量方向的平均最大相对降幅差，"
          f"以起点损失为分母 {100*total_gap:.4f} 个百分点，"
          f"以可降低的损失为分母 {100*adjusted_gap:.4f} 个百分点。")
    return round(available, 6), round(100*total_gap, 2), round(100*adjusted_gap, 2)


def main():
    source = nullcontext(ROOT) if (ROOT/"results").is_dir() else ZipFile(ROOT/"simulation.zip")
    with source as archive:
        minimum = floors(archive)
        momentum = compare(archive, minimum, "direction_linesearch_steps", "动量轨迹")
        zero = compare(archive, minimum, "reverse_path_steps", "零动量轨迹")
        assert momentum == (.012223, 19.09, 27.66)
        assert zero == (.000690, 2.97, 17.03)


if __name__ == "__main__":
    main()
