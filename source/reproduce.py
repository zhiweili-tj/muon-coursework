"""Recompute the main paper in isolation using the existing experiment scripts."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reproduced" / "main"
ROTATION = Path("拓展实验_矩阵与预算") / "rotation"
INPUTS = (
    "momentum_trials", "tuned_development",
    "image_boundary_mnist_steps_confirm", "image_boundary_fashion_steps_confirm",
    "paired_time_rates_mnist", "paired_time_rates_fashion",
    "fashion_schedule_trajectory", "fashion_schedule_confirm_runs",
)
STEPS = [
    ("图 1", "redraw 1 --output figures"),
    ("图 3", "check_regression", "check_regression --exact-polar", "redraw 3 --output figures"),
    ("图 5", "one_step_followup", "fork_effect_scales", "redraw 5 --output figures"),
    ("损失回升的逐步记录", "direction_linesearch", "trace_loss_rises"),
    ("表 3", "regression_grid_check run"),
    ("表 4", "momentum_sweep run"),
    ("表 6", "summarize_paired_time_rates"),
    ("图 8", "confirm_fashion_schedule summarize --output results", "redraw 8 --output figures"),
]


def read(folder, stem):
    with (folder / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def show_results(folder):
    distances = read(folder, "regression_exact_polar")
    count = sum(float(row["exact_polar_distance"]) >= 1 for row in distances)
    print(f"图 3   两个极因子的距离至少为 1 的位置有 {count}/{len(distances)} 个")
    cases = read(folder, "matched_loss_rises")
    over = sum(row["reason"] == "overshoot" for row in cases)
    print(f"损失回升  {len(cases)} 次中有 {over} 次步长超过下降区间")
    intervals = read(folder, "fork_interval_changes")
    for field, step in (("horizon", "4"), ("step", "96")):
        sample = [r for r in intervals if r[field] == step]
        n = sum(int(r["reference_dropped_more"]) for r in sample)
        name = "相对第 4 步" if field == "horizon" else "第 96 步"
        print(f"表 2   到{name}时，始终用动量的一组累计降得更多的有 {n}/{len(sample)} 对")
    gains = {r["checkpoint"]: float(r["paired_gain_pct_median"])
             for r in read(folder, "fork_effect_scales_summary")
             if (r["stratum"], r["level"], r["metric"]) == ("all", "all", "loss")}
    print(f"图 5   训练损失的相对差中位数从 {gains['1']:.2f}% 降至 {gains['final']:.2f}%")
    risks = {r["metric"]: float(r["geometric_mean"])
             for r in read(folder, "regression_prediction_risk") if r["condition"] == "all"}
    print(f"表 3   17 档选参后，0.95 组与零动量组的超额风险比为 {risks['excess_risk']:.2f}，"
          f"总预测损失比为 {risks['prediction_risk']:.3f}")
    comparison = read(folder, "momentum_sweep_summary")
    for row in comparison:
        if row["condition"] == "all" and row["metric"] == "prediction":
            beta = float(row["beta"])
            ratio = float(row["ratio"])
            print(f"表 4   动量系数 {beta:.2f}，总预测损失与零动量之比 {ratio:.4f}")
    for r in read(folder, "paired_time_rates_summary"):
        large, small = float(r["mean_timed_large_ce"]), float(r["mean_timed_small_ce"])
        task = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}[r["dataset"]]
        delta = float(r["mean_timed_delta"])
        lo, hi = float(r["timed_delta_ci95_low"]), float(r["timed_delta_ci95_high"])
        print(f"表 6   {task} 正式训练 10 秒，平均测试交叉熵（纳特/图）小峰值 {small:.4f}，"
              f"大峰值 {large:.4f}，小减大 {delta:+.4f}，95% 配对区间 [{lo:.4f}, {hi:.4f}]，"
              f"相对差 {delta/large:+.1%}")
    contrast = next(r for r in read(folder, "fashion_schedule_confirm_summary")
                    if r["contrast"] == "interaction")
    print(f"图 8b   第 20000 步，长日程减短日程的验证交叉熵增量之差（小峰值减大峰值）"
          f"{float(contrast['mean']):+.5f}，95% 配对区间 "
          f"[{float(contrast['lower95']):.5f}, {float(contrast['upper95']):.5f}]")


def main():
    # The research scripts normally write back into results/ and figures/.
    # Give them only the source inputs so archived summaries cannot mask a failure.
    with TemporaryDirectory(prefix="muon-paper-") as directory:
        work = Path(directory)
        shutil.copytree(ROOT / "source", work / "source", ignore=shutil.ignore_patterns("__pycache__"))
        (work / ROTATION).mkdir(parents=True)
        for name in ("run_rotation.py", "endpoints.csv"):
            shutil.copy2(ROOT / ROTATION / name, work / ROTATION / name)
        results = work / "results"
        results.mkdir()
        for stem in INPUTS:
            shutil.copy2(ROOT / "results" / (stem + ".csv"), results)
        for label, *steps in STEPS:
            print(f"正在复算{label} …", flush=True)
            for step in steps:
                script, *args = step.split()
                cmd = [sys.executable, "-X", "utf8", f"source/{script}.py", *args]
                job = subprocess.run(cmd, cwd=work, env={**os.environ, "MPLBACKEND": "Agg"},
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
                if job.returncode or ("Glyph " in job.stdout and "missing from font" in job.stdout):
                    raise SystemExit(f"{script}.py 运行失败或缺少字形。\n{job.stdout}")
        show_results(results)
        for stem in ("local_descent", "regression_directions", "fork_persistence", "fashion_schedule_paths"):
            for ext in ("pdf", "png", "svg"):
                if not (work / "figures" / f"{stem}.{ext}").is_file():
                    raise SystemExit(f"未生成 {stem}.{ext}")
        shutil.copytree(work / "figures", OUT / "figures", dirs_exist_ok=True)
        (OUT / "results").mkdir(exist_ok=True)
        for path in results.glob("*.csv"):
            if path.stem not in INPUTS:
                shutil.copy2(path, OUT / "results" / path.name)
    print(f"输出目录  {OUT}")


if __name__ == "__main__":
    main()
