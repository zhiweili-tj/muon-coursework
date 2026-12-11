"""Does a denser peak-rate search change 96-step paired regression results?

Run python source/regression_grid_check.py from the extracted simulation package
or the editable report. As in tuned_regression.py, all three methods share three
development seeds, three conditions, and one grid. Select one global peak rate
per method by mean final / initial risk. On the same 24 fresh seeds compare the
winners of the original and refined grids. Identical selected rates are trained
once per method/seed/condition. No confirmation result participates in selection.
Use `python source/regression_grid_check.py summarize` to reselect the frozen
dense-grid recipes from archived development runs and convert confirmation
excess risk into total population prediction risk without retraining.

Frozen primary comparison: refined-grid Muon with momentum coefficient
0.95 / Muon with coefficient 0, measured by final population excess risk. Within a seed average the three log risk ratios over
covariance conditions; then exponentiate the mean and its paired 95% t interval
across seeds. Other contrasts and condition-specific medians are descriptive.
"""
import argparse
import csv
from math import exp, log, sqrt
from statistics import fmean, stdev

import numpy as np

from check_regression import original_runs
from course_evidence import RESULT, write_table
from tuned_regression import CONFIRM as OLD_CONFIRM, METHODS, scores

NEW_SEEDS = tuple(range(673101, 673125))
COARSE = (.003, .01, .03, .1, .3)
# Include the five original floats verbatim. Quarter intervals are evenly
# spaced on the log-rate axis and keep both ends of the existing search range.
DENSE = tuple(sorted((*COARSE, *(a * (b / a) ** (j / 4)
                                for a, b in zip(COARSE, COARSE[1:])
                                for j in (1, 2, 3)))))
T95_DF23 = 2.0686576104190406
# run_rotation.regression uses independent N(0, .08**2) output noise.
# Its evaluation loss is half the squared error, averaged over output coordinates.
NOISE_FLOOR = .08**2 / 2


def select(development, grid):
    selected = {}
    for method in METHODS:
        def score(rate):
            return fmean(row["relative_risk"] for row in development
                         if row["method"] == method and row["rate"] == rate)
        selected[method] = min(grid, key=score)  # first (smaller) rate breaks a tie
    return selected


def check_original_development(development):
    with (RESULT / "tuned_development.csv").open(encoding="utf-8-sig", newline="") as stream:
        archived = {(int(r["seed"]), int(r["condition"]), r["method"], float(r["rate"])):
                    float(r["relative_risk"]) for r in csv.DictReader(stream)}
    replayed = {(r["seed"], r["condition"], r["method"], r["rate"]): r["relative_risk"]
                for r in development if r["rate"] in COARSE}
    assert set(archived) == set(replayed)
    np.testing.assert_allclose([replayed[k] for k in archived], list(archived.values()),
                               rtol=1e-8, atol=1e-12)


def aggregate_ratios(ratios):
    """Aggregate positive ratios by seed before estimating uncertainty."""
    by_seed = [exp(fmean(log(x) for x in group)) for group in zip(*ratios.values())]
    for k, values in [*ratios.items(), ("all", by_seed)]:
        logs = [log(v) for v in values]
        center = fmean(logs)
        half = T95_DF23 * stdev(logs) / sqrt(len(logs))
        q1, med, q3 = np.quantile(values, (.25, .5, .75))
        yield dict(condition=k, seeds=len(values), numerator_lower=sum(v<1 for v in values),
                   ties=sum(v==1 for v in values), q1=q1, median=med, q3=q3,
                   geometric_mean=exp(center), low95=exp(center-half), high95=exp(center+half))


def summarize_risk_scale(development, confirmation, conditions):
    """Compare dense-grid momentum and batch-only Muon on both risk scales."""
    selected = select(development, DENSE)
    num, den = "Muon-momentum", "Muon-batch"
    risk = {(r["seed"], r["condition"], r["method"]): r["final_risk"] for r in confirmation
            if r["method"] in (num, den) and r["rate"] == selected[r["method"]]}
    expected = {(seed, condition, method) for seed in NEW_SEEDS
                for condition in conditions for method in (num, den)}
    if risk.keys() != expected:
        raise ValueError("Incomplete fresh-seed confirmation records")
    result = []
    for metric, offset in (("excess_risk", 0.), ("prediction_risk", NOISE_FLOOR)):
        ratios = {k: [(risk[seed, k, num]+offset)/(risk[seed, k, den]+offset)
                      for seed in NEW_SEEDS] for k in conditions}
        for stats in aggregate_ratios(ratios):
            result.append(dict(metric=metric, noise_floor_added=offset, numerator=num,
                               numerator_rate=selected[num], denominator=den,
                               denominator_rate=selected[den], **stats))
    write_table("regression_prediction_risk.csv", result)
    for row in result:
        if row["condition"] == "all":
            print(row["metric"], row["geometric_mean"], row["low95"], row["high95"])


def from_archive():
    original, _ = original_runs()
    development, confirmation = [], []
    with (RESULT / "regression_grid_runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            numeric = dict(seed=int(row["seed"]), condition=int(row["condition"]),
                           method=row["method"], rate=float(row["rate"]),
                           final_risk=float(row["final_risk"]), relative_risk=float(row["relative_risk"]))
            if row["phase"] == "development":
                development.append(numeric)
            elif row["phase"] == "confirmation":
                confirmation.append(numeric)
            else:
                raise ValueError(f"Unknown phase: {row['phase']}")
    keys = {(r["seed"], r["condition"], r["method"], r["rate"]) for r in development}
    planned = {(s, k, m, lr) for s in original.DEV for k in original.CONDITIONS
               for m in METHODS for lr in DENSE}
    if keys != planned or len(keys) != len(development):
        raise ValueError("Expected one development record per seed, condition, method and rate")
    summarize_risk_scale(development, confirmation, original.CONDITIONS)


def main():
    original, _ = original_runs()
    assert tuple(original.RATES) == COARSE and len(DENSE) == 17
    assert set(NEW_SEEDS).isdisjoint([*original.DEV, *original.SEEDS, *OLD_CONFIRM])
    development = scores(original, original.DEV, {m: DENSE for m in METHODS})
    check_original_development(development)
    locked = {g: select(development, rates) for g, rates in (("coarse", COARSE), ("dense", DENSE))}
    distinct = {m: sorted({lr[m] for lr in locked.values()}) for m in METHODS}
    confirmation = scores(original, NEW_SEEDS, distinct)
    assert len(confirmation) == len(NEW_SEEDS)*len(original.CONDITIONS)*sum(map(len, distinct.values()))
    # With fixed method/seed/condition/replay keys the grid winners can be
    # reconstructed entirely from this single table of unique training runs.
    runs = [dict(phase=phase, **r) for phase, rows in
            (("development", development), ("confirmation", confirmation)) for r in rows]
    write_table("regression_grid_runs.csv", runs)

    risk = {(r["method"], r["rate"], r["condition"], r["seed"]): r["final_risk"]
            for r in confirmation}
    assert len(risk) == len(confirmation)
    pairs = []
    for grid in locked:
        for num, den in (("Muon-momentum", "Muon-batch"), ("Muon-momentum", "AdamW"),
                         ("Muon-batch", "AdamW")):
            pairs.append((grid, num, grid, den))
    for method in METHODS:
        pairs.append(("dense", method, "coarse", method))
    summary = []
    for g, m, h, n in pairs:
        rate1, rate2 = locked[g][m], locked[h][n]
        ratios = {k: [risk[m, rate1, k, s]/risk[n, rate2, k, s] for s in NEW_SEEDS]
                  for k in original.CONDITIONS}
        for stats in aggregate_ratios(ratios):
            summary.append(dict(numerator_grid=g, numerator=m, numerator_rate=rate1,
                                denominator_grid=h, denominator=n, denominator_rate=rate2, **stats))
    write_table("regression_grid_summary.csv", summary)
    summarize_risk_scale(development, confirmation, original.CONDITIONS)
    print("Locked rates", locked)
    print(f"{len(development)} development runs, {len(confirmation)} unique confirmation runs")
    print("Refined grid risk ratios (geometric mean and paired 95% t interval, across seed means)")
    for row in summary:
        if row["condition"]=="all" and row["numerator_grid"]==row["denominator_grid"]=="dense":
            print(row["numerator"], "/", row["denominator"], row["geometric_mean"], row["low95"], row["high95"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize"), nargs="?", default="run")
    if parser.parse_args().action == "summarize":
        from_archive()
    else:
        main()
