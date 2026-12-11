"""Tune three optimizers on the archived grid and compare their locked rates on fresh seeds.

Run python source/tuned_regression.py in the report directory or extracted simulation.
The development criterion is the mean of final/initial population excess risk across
all three development seeds and all three covariance conditions. All configurations
share the same decay schedule. Confirmation uses no additional tuning.
"""
from statistics import fmean

import numpy as np

from check_regression import original_runs
from course_evidence import RESULT, write_table
from momentum_steps import train

METHODS = ("AdamW", "Muon-momentum", "Muon-batch")
CONFIRM = tuple(range(493001, 493013))


def evaluate(original, data, method, rate):
    cov, target, initial, x, y, batches = data
    if method == "Muon-batch":
        return train(original, data, rate, beta=0)[0]
    variant = "Muon" if method == "Muon-momentum" else "AdamW"
    weights = original.path(variant, rate, initial, x, y, batches)
    return original.excess(weights[-1], target, cov)


def scores(original, seeds, rates_by_method):
    rows = []
    for seed in seeds:
        for condition in original.CONDITIONS:
            data = original.regression(seed, condition)
            cov, target, initial = data[:3]
            initial_risk = original.excess(initial, target, cov)
            for method, rates in rates_by_method.items():
                for rate in rates:
                    risk = evaluate(original, data, method, rate)
                    rows.append(dict(seed=seed, condition=condition, method=method, rate=rate,
                                     initial_risk=initial_risk, final_risk=risk,
                                     relative_risk=risk / initial_risk))
    return rows


def main():
    original, _ = original_runs()
    assert set(CONFIRM).isdisjoint([*original.DEV, *original.SEEDS])
    dev = scores(original, original.DEV, {m: original.RATES for m in METHODS})
    # min returns the first (smaller) rate if two scores tie.
    selected = {}
    for method in METHODS:
        means = {r: fmean(row["relative_risk"] for row in dev
                          if row["method"] == method and row["rate"] == r)
                 for r in original.RATES}
        selected[method] = min(means, key=means.get)
    test = scores(original, CONFIRM, {m: [r] for m, r in selected.items()})
    assert len(dev) == 135 and len(test) == 108
    RESULT.mkdir(exist_ok=True)
    write_table("tuned_development.csv", dev)
    write_table("tuned_confirmation.csv", test)

    summary = []
    for condition in original.CONDITIONS:
        risk = {(r["seed"], r["method"]): r["final_risk"] for r in test
                if r["condition"] == condition}
        for method in METHODS:
            values = np.array([risk[s, method] for s in CONFIRM])
            reference = np.array([risk[s, "AdamW"] for s in CONFIRM])
            q1, median, q3 = np.quantile(values, [.25, .5, .75])
            summary.append(dict(condition=condition, method=method, rate=selected[method],
                                n=len(values), q1=q1, median=median, q3=q3,
                                median_ratio_to_adamw=np.median(values/reference),
                                lower_than_adamw=int(np.sum(values < reference))))
        print(condition, "batch below momentum",
              sum(risk[s, "Muon-batch"] < risk[s, "Muon-momentum"] for s in CONFIRM))
    write_table("tuned_summary.csv", summary)
    print("Selected peak rates:", selected)


if __name__ == "__main__":
    main()
