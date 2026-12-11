"""Confirm the two Muon rates within a 10-second update budget.

From an unpacked simulation archive, prepare both official IDX datasets with
source/fetch_image_inputs.py, then run python source/paired_time_rates.py.
The primary outcome is official test cross-entropy. Run the single process
serially. Only whole pairs are checkpointed; a failed pair restarts together.
"""
import argparse
import csv
from pathlib import Path

from image_lr_boundary import CONFIRM, ROOT, SECONDS, SHRINK, original, read_data, run, save_csv, torch

SMALL, LARGE = .00125, .0025
TASKS = ("mnist", "fashion")


def planned_pairs(dataset):
    for position, seed in enumerate(CONFIRM[dataset]):
        small_first = (position + TASKS.index(dataset)) % 2 == 0
        yield seed, (SMALL, LARGE) if small_first else (LARGE, SMALL)


def check_pair(rows, dataset, seed, rates):
    if len(rows) != 2:
        raise ValueError(f"Incomplete pair in {dataset}: {seed}")
    for order, (row, rate) in enumerate(zip(rows, rates), 1):
        if (int(row["seed"]), int(row["within_pair_order"]), float(row["lr"])) != (seed, order, rate):
            raise ValueError(f"Pair order mismatch: {dataset}, {seed}")
        if (row["dataset"], row["method"], row["budget"], row["stage"]) != (dataset, "muon", "time", "confirm"):
            raise ValueError(f"Wrong task or protocol: {dataset}, {seed}")
        if float(row["train_seconds"]) < SECONDS:
            raise ValueError(f"Training ended before the time budget: {dataset}, {seed}")
    for key in ("initial_hash", "first_batch_hash"):
        if rows[0][key] != rows[1][key]:
            raise ValueError(f"{key} mismatch: {dataset}, {seed}")


def warm_up(data):
    # Use disposable models, separate from the confirmation initialization and sampler.
    for rate in (SMALL, LARGE):
        torch.manual_seed(717)
        model = original.base.FashionMLP()
        opts, _ = original.build_optimizers(model, "muon", rate, SHRINK)
        generator = torch.Generator().manual_seed(718)
        for _ in range(8):
            original.one_update(model, opts, data, generator, 1.)


def train(output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for dataset in TASKS:
        path = output / f"paired_time_rates_{dataset}.csv"
        records = []
        if path.exists():
            with path.open(newline="") as stream:
                records = list(csv.DictReader(stream))
        plan = list(planned_pairs(dataset))
        if len(records) % 2 or len(records) > len(plan)*2:
            raise ValueError(f"Unexpected row count: {path}")
        completed = len(records)//2
        for pair_number, (seed, rates) in enumerate(plan[:completed]):
            check_pair(records[2*pair_number:2*pair_number+2], dataset, seed, rates)
        if completed == len(plan):
            continue
        data = read_data(dataset, include_test=True)
        warm_up(data)
        for seed, rates in plan[completed:]:
            pair = []
            for order, rate in enumerate(rates, 1):
                row = run(dataset, "confirm", "time", seed, "muon", rate, data)
                row["within_pair_order"] = order
                pair.append(row)
            check_pair(pair, dataset, seed, rates)
            records.extend(pair)
            save_csv(path, records)
            print(f"{dataset} {seed}: {len(records)//2}/{len(plan)} pairs committed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "paired_time_rates")
    train(parser.parse_args().output)
