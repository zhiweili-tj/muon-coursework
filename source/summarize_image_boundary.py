"""Summarize completed validation selections and paired, final official-test results."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

RATES = {"adamw": (.006, .012), "muon": (.0025, .00125)}
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(folder, dataset, budget):
    prefix = f"image_boundary_{dataset}_{budget}"
    dev = read(folder / f"{prefix}_development.csv")
    confirm = read(folder / f"{prefix}_confirm.csv")
    selected = json.loads((folder / f"{prefix}_selected.json").read_text())
    row = dict(dataset=dataset, budget=budget)
    losses = {}
    for method, rates in RATES.items():
        for label, rate in zip(("old","outer"), rates):
            val = [float(r["validation_ce"]) for r in dev if method == r["method"] and float(r["lr"]) == rate]
            assert len(val) == 2
            row[f"{method}_{label}_val"] = mean(val)
        assert selected[method] == min(rates, key=lambda rate: mean(float(r["validation_ce"]) for r in dev
                                   if r["method"] == method and float(r["lr"]) == rate))
        rows = [r for r in confirm if r["method"] == method and float(r["lr"]) == selected[method]]
        by_seed = {int(r["seed"]):float(r["test_ce"]) for r in rows}
        assert len(rows) == len(by_seed) == 5
        losses[method] = by_seed
        row[f"{method}_selected_lr"] = selected[method]
        row[f"{method}_test_ce"] = mean(by_seed.values())
        row[f"{method}_mean_steps"] = mean(int(r["steps"]) for r in rows)
    assert losses["adamw"].keys() == losses["muon"].keys()
    delta = [v-losses["adamw"][seed] for seed, v in losses["muon"].items()]
    d = mean(delta)
    margin = float(t.ppf(.975,len(delta)-1))*stdev(delta)/(len(delta)**.5)
    row.update(n=len(delta), muon_minus_adamw_test_ce=d,
               ci95_low=d-margin, ci95_high=d+margin, muon_wins=sum(v<0 for v in delta))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT / "results")
    parser.add_argument("--budget",choices=("steps","time","both"),default="both")
    args = parser.parse_args()
    budgets = ("steps","time") if args.budget == "both" else [args.budget]
    rows = [summarize(args.results, ds, budget) for budget in budgets for ds in ("mnist","fashion")]
    target = args.results / f"image_boundary_summary_{args.budget}.csv"
    with target.open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
