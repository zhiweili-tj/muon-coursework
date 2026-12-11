"""Repeat the original two-rate Muon selection after omitting each development seed.

All four dataset/budget settings and both archived development seeds per setting
are included. Negative validation_ce_small_minus_large favors 0.00125. A row
with no omitted_seed is the original two-seed selection. The other rows use a
single retained seed. This is a sensitivity check on existing development runs,
not an estimate over fresh development seeds. No test or confirmation loss is used.

Usage from the extracted simulation package: python source/selection_sensitivity.py
"""

import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEV = {"mnist": (2003, 2011), "fashion": (1901, 1907)}
SMALL, LARGE = 0.00125, 0.0025


def recompute(dataset, budget, seeds):
    prefix = RESULTS / f"image_boundary_{dataset}_{budget}"
    source = prefix.with_name(prefix.name + "_development.csv")
    with source.open(encoding="utf-8", newline="") as stream:
        raw = [r for r in csv.DictReader(stream) if r["method"] == "muon"]
    runs = {(int(r["seed"]), float(r["lr"])): r for r in raw}
    keys = {(seed, lr) for seed in seeds for lr in (SMALL, LARGE)}
    if set(runs) != keys or len(raw) != len(keys):
        raise ValueError(f"Incomplete or duplicated validation pairs in {source.name}")
    for seed in seeds:
        pair = [runs[seed, lr] for lr in (SMALL, LARGE)]
        for r in pair:
            if (r["stage"] != "development" or r["dataset"] != dataset
                or r["budget"] != budget or not isfinite(float(r["validation_ce"]))):
                raise ValueError(f"Unexpected validation record in {source.name}")
            if budget == "steps" and int(r["steps"]) != 3600:
                raise ValueError(f"Unexpected training horizon in {source.name}")
        fields = ("initial_hash", "first_batch_hash")
        if budget == "steps":
            fields += ("batch_hash",)
        if any(not pair[0][f] or pair[0][f] != pair[1][f] for f in fields):
            raise ValueError(f"Validation runs are not paired: {dataset} {budget} {seed}")
    selected_file = prefix.with_name(prefix.name + "_selected.json")
    archived = json.loads(selected_file.read_text(encoding="utf-8"))["muon"]
    for omitted in (None, *seeds):
        retained = [seed for seed in seeds if seed != omitted]
        ce = {lr: mean(float(runs[seed, lr]["validation_ce"]) for seed in retained)
              for lr in (SMALL, LARGE)}
        # The original image_lr_boundary.py tests LARGE first, including on ties.
        winner = min((LARGE, SMALL), key=ce.get)
        if omitted is None and winner != archived:
            raise ValueError(f"Archived winner not reproduced for {dataset} {budget}")
        yield dict(dataset=dataset, budget=budget,
                   retained_seeds="|".join(map(str, retained)), omitted_seed=omitted,
                   validation_ce_small=ce[SMALL], validation_ce_large=ce[LARGE],
                   validation_ce_small_minus_large=ce[SMALL] - ce[LARGE],
                   tied=int(ce[SMALL] == ce[LARGE]), selected_lr=winner,
                   archived_two_seed_lr=archived, agrees_with_two_seed=int(winner == archived))


def main():
    rows = [r for dataset, seeds in DEV.items() for budget in ("steps", "time")
            for r in recompute(dataset, budget, seeds)]
    output = RESULTS / "selection_sensitivity.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} selections to {output}")


if __name__ == "__main__":
    main()
