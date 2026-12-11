"""One-step outward learning-rate extension at fixed shrinkage in two image tasks.

Run from an extracted simulation package with the original IDX files in place.
Default: both datasets, 3,600-update budget. Pass --budget time for a separate
10 seconds of measured CPU training updates. Execute time jobs serially.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "preparation"
sys.path.insert(0, str(PREP / "next_research_20261114/source"))
import run_joint_search as original

DATA = {
    "mnist": (PREP / "supplement_plan_20261115/data/mnist",
              PREP / "supplement_plan_20261115/results/transfer_mnist/split_indices.npz"),
    "fashion": (PREP / "coursework_completion_20261112/data",
                PREP / "coursework_completion_20261112/results/split_indices.npz"),
}
DEV = {"mnist": (2003, 2011), "fashion": (1901, 1907)}
CONFIRM = {"mnist": tuple(range(412101, 412106)), "fashion": tuple(range(412201, 412206))}
RATES = {"adamw": (.006, .012), "muon": (.0025, .00125)}
SHRINK = .0003
STEPS = 3600
SECONDS = 10.


def read_data(dataset, include_test):
    folder, split = DATA[dataset]
    def pair(part):
        x = original.base.read_idx(folder / f"{part}-images-idx3-ubyte.gz")
        y = original.base.read_idx(folder / f"{part}-labels-idx1-ubyte.gz")
        n = 60000 if part == "train" else 10000
        assert x.shape == (n, 28, 28) and y.shape == (n,)
        return torch.from_numpy(x.reshape(n, -1)).float().div_(255), torch.from_numpy(y.astype(np.int64))
    x, y = pair("train")
    with np.load(split) as frozen:
        tr, va = frozen["train"], frozen["validation"]
        assert len(tr) == 54000 and len(va) == 6000
        assert np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(len(y)))
        data = {"train": (x[tr], y[tr]), "validation": (x[va], y[va])}
    if include_test:
        data["test"] = pair("t10k")
    return data


def run(dataset, stage, budget, seed, method, lr, data, *, step_limit=STEPS):
    torch.manual_seed(seed)
    model = original.base.FashionMLP()
    init_hash = original.base.initial_fingerprint(model)
    opts, _ = original.build_optimizers(model, method, lr, SHRINK)
    rng = torch.Generator().manual_seed(seed + 100000)
    steps, train_time = 0, 0.
    digest = hashlib.sha256()
    first = None
    while (steps < step_limit if budget == "steps" else train_time < SECONDS):
        t0 = perf_counter()
        progress = steps / (step_limit-1) if budget == "steps" else train_time / SECONDS
        factor = original.base.schedule(progress)
        idx, _, _ = original.one_update(model, opts, data, rng, factor)
        train_time += perf_counter() - t0
        digest.update(idx.numpy().tobytes())
        steps += 1
        if steps == 1:
            first = digest.hexdigest()
    _, _, val = original.predict(model, data["validation"])
    row = dict(dataset=dataset, stage=stage, budget=budget, seed=seed, method=method,
               lr=lr, shrink=SHRINK, steps=steps, train_seconds=train_time,
               initial_hash=init_hash, first_batch_hash=first, batch_hash=digest.hexdigest(),
               validation_ce=val["ce"], validation_accuracy=val["accuracy"],
               test_ce="", test_accuracy="")
    if stage == "confirm":
        _, _, test = original.predict(model, data["test"])
        row.update(test_ce=test["ce"], test_accuracy=test["accuracy"])
    for metric in ("validation_ce", "test_ce"):
        if row[metric] != "" and not np.isfinite(row[metric]):
            raise ValueError(f"Nonfinite {metric}: {row}")
    return row


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def stage_runs(dataset, budget, stage, grid, output):
    path = output / f"image_boundary_{dataset}_{budget}_{stage}.csv"
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    done = {(int(r["seed"]), r["method"], float(r["lr"])) for r in rows}
    seeds = DEV[dataset] if stage == "development" else CONFIRM[dataset]
    jobs = [(s, m, lr) for s in seeds for m, rates in grid.items() for lr in rates]
    assert done <= set(jobs)
    # Fixed, outcome-independent round order; seed groups remain paired.
    rng = random.Random(20261130 + int(stage == "confirm") + 10 * int(dataset == "fashion"))
    jobs = [job for s in seeds for job in rng.sample([j for j in jobs if j[0] == s], len(jobs)//len(seeds))]
    if len(done) != len(jobs):
        data = read_data(dataset, stage == "confirm")
        if budget == "time":
            # Initialize kernels before any measured run; all timed models then restart from seed.
            for method, (lr, _) in RATES.items():
                torch.manual_seed(717)
                model = original.base.FashionMLP()
                opts, _ = original.build_optimizers(model, method, lr, SHRINK)
                g = torch.Generator().manual_seed(718)
                for _ in range(8):
                    original.one_update(model, opts, data, g, 1.)
        for seed, method, lr in jobs:
            if (seed, method, lr) in done:
                continue
            row = run(dataset, stage, budget, seed, method, lr, data)
            rows.append(row)
            save_csv(path, rows)
            print(dataset, stage, budget, len(rows), "/", len(jobs), method, lr,
                  f"{row['steps']} updates in {row['train_seconds']:.2f}s", flush=True)
    for seed in seeds:
        group = [r for r in rows if int(r["seed"]) == seed]
        for key in ("initial_hash", "first_batch_hash") + (("batch_hash",) if budget == "steps" else ()):
            assert len({r[key] for r in group}) == 1
    return rows


def experiment(dataset, budget, output, stage):
    if stage in ("all", "development"):
        dev = stage_runs(dataset, budget, "development", RATES, output)
        selected = {m: min(rates, key=lambda lr: mean(float(r["validation_ce"]) for r in dev
                    if r["method"] == m and float(r["lr"]) == lr)) for m, rates in RATES.items()}
        dest = output / f"image_boundary_{dataset}_{budget}_selected.json"
        dest.write_text(json.dumps(selected, indent=2) + "\n")
    if stage in ("all", "confirm"):
        selected = json.loads((output / f"image_boundary_{dataset}_{budget}_selected.json").read_text())
        grid = RATES if budget == "steps" else {m: (rate,) for m, rate in selected.items()}
        stage_runs(dataset, budget, "confirm", grid, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mnist","fashion","both"), default="both")
    parser.add_argument("--budget", choices=("steps","time"), default="steps")
    parser.add_argument("--stage", choices=("all","development","confirm"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "image_boundary")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    for ds in DATA if args.dataset == "both" else (args.dataset,):
        experiment(ds, args.budget, args.output, args.stage)
