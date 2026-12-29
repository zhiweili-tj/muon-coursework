"""Six momentum coefficients, individually tuned on the same 17 learning rates.

Run: python source/momentum_sweep.py
Reaggregate the saved runs without training: python source/momentum_sweep.py summarize

Table 4 extends Table 3 using a separate set of 24 confirmation seeds.
Freeze the best positive-beta configuration using only the development criterion.
Evaluate that comparison on 24 unused seeds. Other pairwise comparisons against
zero have pointwise and Bonferroni intervals across the five positive betas.
"""
import argparse
import csv
from itertools import product
from math import exp, log, sqrt
from statistics import fmean, stdev

from scipy.stats import t
from check_regression import original_runs
from course_evidence import RESULT, write_table
from momentum_steps import train
from regression_grid_check import DENSE, NEW_SEEDS, NOISE_FLOOR
from tuned_regression import CONFIRM

BETAS = (0., .5, .8, .9, .95, .99)
SEEDS = tuple(range(784101, 784125))
RUNS = "momentum_sweep_runs.csv"


def simulate(original, phase, seeds, grid):
    rows = []
    for seed, k in product(seeds, original.CONDITIONS):
        data = original.regression(seed, k)
        cov, target, initial = data[:3]
        start = original.excess(initial, target, cov)
        for beta in BETAS:
            for lr in grid[beta]:
                risk, _ = train(original, data, lr, beta)
                rows.append(dict(phase=phase, seed=seed, condition=k, beta=beta,
                                 lr=lr, initial_risk=start, final_risk=risk))
    return rows


def read():
    with (RESULT / RUNS).open(encoding="utf-8-sig", newline="") as f:
        return [dict(phase=r["phase"], seed=int(r["seed"]), condition=int(r["condition"]),
                     beta=float(r["beta"]), lr=float(r["lr"]),
                     initial_risk=float(r["initial_risk"]), final_risk=float(r["final_risk"]))
                for r in csv.DictReader(f)]


def choose(rows, original):
    scores = {(r["beta"], r["lr"], r["seed"], r["condition"]):
              r["final_risk"] / r["initial_risk"] for r in rows}
    if set(scores) != set(product(BETAS, DENSE, original.DEV, original.CONDITIONS)) or len(rows) != len(scores):
        raise ValueError("Incomplete or duplicated development grid")
    means = {(b, lr): fmean(scores[b, lr, s, k] for s, k in product(original.DEV, original.CONDITIONS))
             for b, lr in product(BETAS, DENSE)}
    # Ties go to the smaller rate, then smaller beta.
    rates = {b: min(DENSE, key=lambda lr: means[b, lr]) for b in BETAS}
    positive = min(BETAS[1:], key=lambda b: means[b, rates[b]])
    return rates, positive, means


def summarize(original, confirm, rates, positive, means):
    risk = {(r["beta"], r["seed"], r["condition"]): r["final_risk"] for r in confirm}
    if set(risk) != set(product(BETAS, SEEDS, original.CONDITIONS)) or len(confirm) != len(risk):
        raise ValueError("Incomplete or duplicated confirmation grid")
    if any(r["lr"] != rates[r["beta"]] for r in confirm):
        raise ValueError("Confirmation learning rates do not match the development selection")
    pairs, summary = [], []
    for b in BETAS:
        for k in (*original.CONDITIONS, "all"):
            ks = original.CONDITIONS if k == "all" else (k,)
            for metric, floor in [("excess", 0.), ("prediction", NOISE_FLOOR)]:
                logs = []
                for s in SEEDS:
                    value = fmean(log((risk[b, s, c] + floor) / (risk[0., s, c] + floor)) for c in ks)
                    pairs.append(dict(beta=b, lr=rates[b], condition=k, seed=s,
                                      metric=metric, log_ratio=value, ratio=exp(value)))
                    logs.append(value)
                n = len(logs)
                m, se = fmean(logs), stdev(logs) / sqrt(n)
                interval = t.ppf(.975, n-1) * se
                simultaneous = t.ppf(1 - .025 / (len(BETAS)-1), n-1) * se
                row = dict(beta=b, lr=rates[b], condition=k, metric=metric, seeds=n,
                           selected_positive=int(b == positive), dev_score=means[b, rates[b]],
                           beta_lower=sum(x < 0 for x in logs), zero_lower=sum(x > 0 for x in logs),
                           ratio=exp(m), low95=exp(m-interval), high95=exp(m+interval),
                           bonf_low=exp(m-simultaneous), bonf_high=exp(m+simultaneous))
                summary.append(row)
                if k == "all":
                    print(f"{b:.2f} lr={rates[b]:.6f} {metric:10s} {exp(m):.6f} "
                          f"[{row['low95']:.6f},{row['high95']:.6f}] "
                          f"adjusted [{row['bonf_low']:.6f},{row['bonf_high']:.6f}] "
                          f"zero lower {row['zero_lower']}/{n}")
    write_table("momentum_sweep_pairs.csv", pairs)
    write_table("momentum_sweep_summary.csv", summary)


def main(action):
    original, _ = original_runs()
    if not set(SEEDS).isdisjoint([*NEW_SEEDS, *CONFIRM, *original.DEV, *original.SEEDS]):
        raise ValueError("Confirmation seeds overlap earlier experiments")
    if action == "run":
        dev = simulate(original, "development", original.DEV, {b: DENSE for b in BETAS})
    else:
        rows = read()
        dev = [r for r in rows if r["phase"] == "development"]
    rates, positive, means = choose(dev, original)
    print("Best nonzero beta on development:", positive, "rates:", rates, flush=True)
    if action == "run":
        held = simulate(original, "confirmation", SEEDS, {b: (rates[b],) for b in BETAS})
        write_table(RUNS, dev + held)
    else:
        held = [r for r in rows if r["phase"] == "confirmation"]
        if len(dev) + len(held) != len(rows):
            raise ValueError("Unknown phase")
    print(len(dev), "development and", len(held), "confirmation runs")
    summarize(original, held, rates, positive, means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize"), default="run", nargs="?")
    main(parser.parse_args().action)
