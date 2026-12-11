"""Recompute the within-Muon learning-rate comparison, checking costs and two trajectory counts.

Run python source/coursework_summary.py from the extracted simulation package.
The learning-rate contrast is 0.00125 minus 0.0025. Only held-out seed pairs
receive intervals (two-sided, unadjusted 95% paired t). Empty fields denote
comparisons that were not run. For checking costs, "mixed" is the expected
value under the fitted randomized policy, computed per seed by budget_cost.py.
"""
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from scipy.stats import t

from summarize_image_boundary import ROOT, read

RESULTS = ROOT / "results"
SMALL = 0.00125
LARGE = 0.0025


def compare_rates(dataset, budget, stage):
    records = read(RESULTS / f"image_boundary_{dataset}_{budget}_{stage}.csv")
    metric = "validation_ce" if stage == "development" else "test_ce"
    scores = {SMALL: {}, LARGE: {}}
    for record in records:
        if record["method"] != "muon":
            continue
        rate, seed = float(record["lr"]), int(record["seed"])
        if seed in scores[rate]:
            raise ValueError(f"Repeated observation: {dataset}, {budget}, {stage}, {rate}, {seed}")
        scores[rate][seed] = float(record[metric])

    seed_count = 2 if stage == "development" else 5
    expected_rates = {SMALL} if (budget, stage) == ("time", "confirm") else {SMALL, LARGE}
    if {rate for rate, obs in scores.items() if obs} != expected_rates:
        raise ValueError(f"Unexpected rate coverage: {dataset}, {budget}, {stage}")
    for rate in expected_rates:
        if len(scores[rate]) != seed_count:
            raise ValueError(f"Unexpected seed count: {dataset}, {budget}, {stage}, {rate}")
    small, large = scores[SMALL], scores[LARGE]
    if large and small.keys() != large.keys():
        raise ValueError(f"Unpaired seeds: {dataset}, {budget}, {stage}")
    deltas = [small[s] - large[s] for s in sorted(large)]
    diff = mean(deltas) if deltas else None
    low, high = None, None
    if stage == "confirm" and deltas:
        n = len(deltas)
        margin = float(t.ppf(0.975, n - 1)) * stdev(deltas) / sqrt(n)
        low, high = diff - margin, diff + margin
    return dict(dataset=dataset, budget=budget, stage=stage, metric=metric,
                n_00125=len(small), n_0025=len(large),
                mean_00125=mean(small.values()),
                mean_0025=mean(large.values()) if large else None,
                n_pairs=len(deltas), mean_small_minus_large=diff,
                paired_ci95_low=low, paired_ci95_high=high,
                n_small_lower=sum(d < 0 for d in deltas) if deltas else None)


def summarize_cost(dataset, method, records):
    group = [r for r in records if (r["dataset"], r["method"]) == (dataset, method)]
    if len(group) != 5 or len({r["seed"] for r in group}) != 5:
        raise ValueError(f"Expected five distinct fitting seeds: {dataset}, {method}")

    def average(field):
        return mean(float(r[field]) for r in group)

    zero_t, mixed_t = average("fixed_train_seconds"), average("mixed_train_seconds")
    zero_ce, mixed_ce = average("fixed_validation_ce"), average("mixed_validation_ce")
    return dict(dataset=dataset, method=method, n_fitting_seeds=len(group),
                zero_seconds=zero_t, mixed_40_seconds=mixed_t,
                extra_time_percent=100 * (mixed_t / zero_t - 1),
                zero_validation_ce=zero_ce, mixed_40_validation_ce=mixed_ce,
                ce_reduction_zero_minus_mixed=zero_ce - mixed_ce)


def save(name, rows):
    target = RESULTS / name
    output = NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                dir=target.parent, delete=False)
    tmp = Path(output.name)
    try:
        with output:
            writer = csv.DictWriter(output, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    rate_results = [compare_rates(ds, budget, stage)
                    for ds in ("mnist", "fashion") for budget in ("steps", "time")
                    for stage in ("development", "confirm")]
    costs = read(RESULTS / "budget_cost_pairs.csv")
    cost_results = [summarize_cost(ds, method, costs) for ds in ("mnist", "fashion")
                    for method in ("adamw", "muon")]
    directions = read(RESULTS / "regression_directions.csv")
    outside = [r for r in directions if float(r["error_to_gradient"]) >= 1]
    descending = sum(float(r["full_gradient_gain"]) > 0 for r in outside)
    trajectory = [r for r in read(RESULTS / "convergence_steps.csv")
                  if r["method"] == "exact" and int(r["T"]) == 64]
    increases = sum(float(r["next_loss"]) > float(r["loss"]) for r in trajectory)
    print(f"Descent directions among steps outside the error bound: "
          f"{descending}/{len(outside)} ({len(directions)} steps in all)")
    print(f"Loss increases on the exact direction trajectory, T=64: "
          f"{increases}/{len(trajectory)}")
    save("image_lr_within_muon.csv", rate_results)
    save("check_cost_summary.csv", cost_results)


if __name__ == "__main__":
    main()
