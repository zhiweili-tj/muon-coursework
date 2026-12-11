"""Recompute the paired Muon rate effects and their changes across budgets.

Default inputs/outputs are in results/. For another timing run, pass its
folder as --timed; the archived 3,600-step runs still come from --fixed.
For each task the contrast is test CE at 0.00125 minus test CE at 0.0025.
The interaction is the same seed's timed contrast minus its fixed-step contrast.
The intervals are individual two-sided 95% paired t intervals over five seeds.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from math import sqrt
from tempfile import NamedTemporaryFile

from scipy.stats import t

from summarize_image_boundary import ROOT, read


def save_csv(path, rows):
    with NamedTemporaryFile(dir=path.parent, mode="w", newline="", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(path)


def index(records, dataset, budget):
    rows = {}
    for r in records:
        if r["method"] != "muon":
            continue
        if (r["dataset"], r["budget"], r["stage"]) != (dataset, budget, "confirm"):
            raise ValueError(f"Wrong protocol for {dataset} {budget}")
        key = int(r["seed"]), float(r["lr"])
        if key in rows or key[1] not in (.00125, .0025):
            raise ValueError(f"Unexpected or duplicate seed/rate: {key}")
        rows[key] = r
    return rows


def paired_records(dataset, fixed_dir, timed_dir):
    fixed = index(read(fixed_dir / f"image_boundary_{dataset}_steps_confirm.csv"), dataset, "steps")
    timed = index(read(timed_dir / f"paired_time_rates_{dataset}.csv"), dataset, "time")
    seeds = sorted({s for s, rate in fixed})
    if len(seeds) != 5 or len(fixed) != 10 or timed.keys() != fixed.keys():
        raise ValueError(f"Incomplete confirmation data: {dataset}")
    pairs = []
    for seed in seeds:
        fs, fl = fixed[seed, .00125], fixed[seed, .0025]
        ts, tl = timed[seed, .00125], timed[seed, .0025]
        for key in ("initial_hash", "first_batch_hash"):
            if len({r[key] for r in (fs, fl, ts, tl)}) != 1:
                raise ValueError(f"Mismatch across budgets or rates: {dataset} {seed} {key}")
        if int(fs["steps"]) != 3600 or int(fl["steps"]) != 3600 or fs["batch_hash"] != fl["batch_hash"]:
            raise ValueError(f"Unmatched fixed-length training data: {dataset} {seed}")
        if {int(ts["within_pair_order"]), int(tl["within_pair_order"])} != {1, 2}:
            raise ValueError(f"Invalid pair order: {dataset} {seed}")
        pair = dict(dataset=dataset, seed=seed, small_rate_within_pair_order=int(ts["within_pair_order"]),
                    fixed_small_ce=float(fs["test_ce"]), fixed_large_ce=float(fl["test_ce"]),
                    timed_small_ce=float(ts["test_ce"]), timed_large_ce=float(tl["test_ce"]),
                    timed_small_steps=int(ts["steps"]), timed_large_steps=int(tl["steps"]))
        pair["fixed_delta"] = pair["fixed_small_ce"] - pair["fixed_large_ce"]
        pair["timed_delta"] = pair["timed_small_ce"] - pair["timed_large_ce"]
        pair["timed_minus_fixed_delta"] = pair["timed_delta"] - pair["fixed_delta"]
        pairs.append(pair)
    return pairs


def summarize(dataset, pairs):
    result = dict(dataset=dataset, n=len(pairs))
    for field in ("fixed_small_ce", "fixed_large_ce", "timed_small_ce", "timed_large_ce",
                  "timed_small_steps", "timed_large_steps"):
        result["mean_" + field] = mean(p[field] for p in pairs)
    n = len(pairs)
    critical = float(t.ppf(.975, n - 1))
    for field in ("fixed_delta", "timed_delta", "timed_minus_fixed_delta"):
        values = [p[field] for p in pairs]
        center = mean(values)
        half = critical * stdev(values) / sqrt(n)
        result["mean_" + field] = center
        result[field + "_ci95_low"] = center - half
        result[field + "_ci95_high"] = center + half
        result[field + "_below_zero"] = sum(x < 0 for x in values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=ROOT / "results")
    parser.add_argument("--timed", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    pairs, totals = [], []
    for ds in ("mnist", "fashion"):
        rows = paired_records(ds, args.fixed, args.timed)
        pairs.extend(rows)
        totals.append(summarize(ds, rows))
    for name, records in (("by_seed", pairs), ("summary", totals)):
        save_csv(args.timed / f"paired_time_rates_{name}.csv", records)
    for row in totals:
        print(row)


if __name__ == "__main__":
    main()
