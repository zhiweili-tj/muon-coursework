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
    ("图 1", "plot_local_descent"),
    ("图 2", "check_regression", "check_regression --exact-polar", "plot_regression_directions"),
    ("图 3", "one_step_followup", "fork_effect_scales", "plot_fork_persistence"),
    ("表 1", "regression_grid_check run"),
    ("表 2", "summarize_paired_time_rates"),
    ("图 4", "confirm_fashion_schedule summarize --output results", "plot_fashion_schedule"),
]


def read(folder, stem):
    with (folder / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def show_results(folder):
    distances = read(folder, "regression_exact_polar")
    count = sum(float(row["exact_polar_distance"]) >= 1 for row in distances)
    print(f"图 2   两个极因子的距离至少为 1 的位置有 {count}/{len(distances)} 个")
    gains = {r["checkpoint"]: float(r["paired_gain_pct_median"])
             for r in read(folder, "fork_effect_scales_summary")
             if (r["stratum"], r["level"], r["metric"]) == ("all", "all", "loss")}
    print(f"图 3   训练损失的相对差中位数从 {gains['1']:.2f}% 降至 {gains['final']:.2f}%")
    risks = {r["metric"]: float(r["geometric_mean"])
             for r in read(folder, "regression_prediction_risk") if r["condition"] == "all"}
    print(f"表 1   17 档选参后，有动量组与无动量组的超额风险比为 {risks['excess_risk']:.2f}，"
          f"总预测损失比为 {risks['prediction_risk']:.3f}")
    for r in read(folder, "paired_time_rates_summary"):
        large, small = float(r["mean_timed_large_ce"]), float(r["mean_timed_small_ce"])
        task = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}[r["dataset"]]
        print(f"表 2   {task} 的测试交叉熵从 {large:.4f} 降至 {small:.4f}，"
              f"降幅 {(large-small)/large:.1%}")
    contrast = next(r for r in read(folder, "fashion_schedule_confirm_summary")
                    if r["contrast"] == "interaction")
    print(f"图 4   换成长日程后，大峰值组的验证交叉熵比小峰值组多升 {-float(contrast['mean']):.5f}")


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
