"""Compare absolute and same-checkpoint effects in the recorded one-step forks.

Run from an extracted simulation archive with Python 3.8+. For each seed and
checkpoint, average the absolute reference-minus-branch differences and the
within-fork percentages 100 * (reference - branch) / reference. For sensitivity
also compute 100 * (1 - geometric mean of the branch/reference ratios).
Give every seed equal weight in the median and quartiles. Terminal strata
summarize the three conditions or three fork locations within each seed.
"""
import csv
from collections import defaultdict
from math import expm1, isfinite, log1p
from pathlib import Path
from statistics import fmean, median, quantiles

RESULTS = Path(__file__).resolve().parents[1] / "results"
FORKS = (33, 49, 65)
CONDITIONS = (1, 16, 64)
HORIZONS = (1, 4, 16, 32)
TERMINAL_STEP = 96


def read_groups():
    groups = defaultdict(list)
    with (RESULTS / "one_step_followup_forks.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            c, f, s, step, h = (int(r[k]) for k in ("condition", "fork", "seed", "step", "horizon"))
            assert h == step - f + 1 and f in FORKS and c in CONDITIONS
            memberships = []
            if h in HORIZONS:
                memberships.append((str(h), "all", "all"))
            if step == TERMINAL_STEP:
                memberships.extend([("final", "all", "all"), ("final", "fork", str(f)),
                                    ("final", "condition", str(c))])
            for group in memberships:
                groups[(*group, s)].append(r)
    return groups


def per_seed(groups):
    rows = []
    for (checkpoint, stratum, level, seed), observations in groups.items():
        cells = {(int(r["condition"]), int(r["fork"])) for r in observations}
        expected = {(c, f) for c in CONDITIONS for f in FORKS
                    if (stratum != "condition" or str(c) == level)
                    and (stratum != "fork" or str(f) == level)}
        assert cells == expected and len(observations) == len(expected)
        for metric in ("loss", "risk"):
            refs = [float(r[f"{metric}_reference"]) for r in observations]
            branches = [float(r[f"{metric}_branch"]) for r in observations]
            if any(not isfinite(x) or x <= 0 for x in refs + branches):
                raise ValueError(f"A nonpositive or nonfinite {metric} has no log ratio.")
            gaps = [ref - branch for ref, branch in zip(refs, branches)]
            mean_log_ratio = fmean(log1p(-gap / ref) for gap, ref in zip(gaps, refs))
            rows.append(dict(checkpoint=checkpoint, stratum=stratum, level=level, metric=metric, seed=seed,
                             n_forks=len(gaps),
                             prefork_reference_mean=fmean(float(r[f"{metric}_before"]) for r in observations),
                             reference_mean=fmean(refs), branch_mean=fmean(branches),
                             absolute_gain=fmean(gaps), paired_gain_pct=100 * fmean(gap / ref for gap, ref in zip(gaps, refs)),
                             paired_geometric_gain_pct=-100 * expm1(mean_log_ratio),
                             n_forks_lower=sum(gap > 0 for gap in gaps)))
    return rows


def summarize(seed_rows):
    strata = defaultdict(list)
    for row in seed_rows:
        strata[row["checkpoint"], row["stratum"], row["level"], row["metric"]].append(row)
    output = []
    for (checkpoint, stratum, level, metric), obs in strata.items():
        assert len({r["seed"] for r in obs}) == len(obs) == 12
        summary = dict(checkpoint=checkpoint, stratum=stratum, level=level, metric=metric, n_seeds=len(obs),
                       n_forks=sum(r["n_forks"] for r in obs),
                       n_forks_lower=sum(r["n_forks_lower"] for r in obs),
                       prefork_reference_median=median(r["prefork_reference_mean"] for r in obs),
                       current_reference_median=median(r["reference_mean"] for r in obs))
        for field in ("absolute_gain", "paired_gain_pct", "paired_geometric_gain_pct"):
            values = [r[field] for r in obs]
            quartiles = quantiles(values, n=4, method="inclusive")
            for name, value in zip(("q1", "median", "q3"), quartiles):
                summary[f"{field}_{name}"] = value
            summary[f"{field}_positive_seeds"] = sum(x > 0 for x in values)
        output.append(summary)
    return output


def write(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    seeds = per_seed(read_groups())
    summary = summarize(seeds)
    assert len(seeds) == 264 and len(summary) == 22
    write("fork_effect_scales_seeds.csv", seeds)
    write("fork_effect_scales_summary.csv", summary)
    for r in summary:
        if r["stratum"] == "all":
            print(f"{r['checkpoint']:>5} {r['metric']:>4}   "
                  f"median absolute gain {r['absolute_gain_median']:.7f}; "
                  f"median reduction {r['paired_gain_pct_median']:.3f}%; "
                  f"geometric check {r['paired_geometric_gain_pct_median']:.3f}%")


if __name__ == "__main__":
    main()
