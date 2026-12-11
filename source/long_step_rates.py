"""Compare the two frozen Muon rates at a common 20,000-update horizon.

The common horizon was chosen from the previous experiment's mean timed Muon
counts (22,132 MNIST, 19,868 Fashion), before examining the new paired runs.
Use the original inputs and split. Both rates see the entire same batch stream.
Results are written separately from the 3,600-step and 10-second experiments.
"""
import argparse
import csv
from pathlib import Path

import torch
from image_lr_boundary import ROOT, read_data, run, save_csv
from paired_time_rates import TASKS, planned_pairs

LONG_STEPS = 20_000


def check(rows, dataset, seed, rates):
    if len(rows) != 2:
        raise ValueError(f"Incomplete pair for {dataset}/{seed}")
    for row, rate in zip(rows, rates):
        observed = (row["dataset"], row["stage"], row["method"], row["budget"],
                    int(row["seed"]), float(row["lr"]), int(row["steps"]))
        expected = (dataset, "confirm", "muon", "steps", seed, rate, LONG_STEPS)
        if expected != observed:
            raise ValueError(f"Incorrect long-horizon configuration: {observed}")
    for field in ("initial_hash", "first_batch_hash", "batch_hash"):
        if rows[0][field] != rows[1][field]:
            raise ValueError(f"Unpaired {field} in {dataset}/{seed}")


def train(dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"long_step_rates_{dataset}.csv"
    records = []
    if path.exists():
        with path.open(newline="") as stream:
            records = list(csv.DictReader(stream))
    plan = list(planned_pairs(dataset))
    if len(records) % 2 or len(records) > len(plan)*2:
        raise ValueError(f"Unexpected number of saved pairs in {path}")
    completed = len(records)//2
    for i, (seed, rates) in enumerate(plan[:completed]):
        check(records[2*i:2*i+2], dataset, seed, rates)
    if completed == len(plan):
        return
    data = read_data(dataset, include_test=True)
    for seed, rates in plan[completed:]:
        pair = [run(dataset, "confirm", "steps", seed, "muon", rate, data,
                    step_limit=LONG_STEPS) for rate in rates]
        check(pair, dataset, seed, rates)
        records.extend(pair)
        save_csv(path, records)
        print(f"{dataset} seed {seed}: {len(records)//2}/{len(plan)} pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*TASKS, "both"), default="both")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "long_step_rates")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in TASKS if args.dataset == "both" else (args.dataset,):
        train(name, args.output)
