"""Replay the two frozen Fashion-MNIST Muon rates under two schedules.

Use the simulation package's original Fashion IDX files and split. In the
3,600-step schedule, continue from update 3,600 with the same optimizer state
and uninterrupted batches at the schedule's terminal factor (0.1). In the
20,000-step schedule, stretch the original warmup/cosine schedule to 20,000.
Checkpoints were specified before training. The independent training probe
uses 6,000 uniformly sampled training positions and never changes training.
Both the probe and the 6,000-image validation split are fixed across seeds.
Evaluation does not read test data. Intervals concern variation across model
seeds conditional on these two panels and are pointwise, without adjustment.
"""
import argparse
import csv
import hashlib
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(412201, 412206))
RATES = (.00125, .0025)
SCHEDULES = (3600, 20000)
CHECKPOINTS = (0, 1000, 2000, 3600, 6000, 10000, 15000, 20000)
PANEL_SEED = 20261130
PANEL_SIZE = 6000
T975_DF4 = 2.7764451051977987
RAW_FILE = "fashion_schedule_trajectory.csv"
METRICS = ("train_ce", "train_accuracy", "validation_ce", "validation_accuracy",
           "validation_wrong_ce_mass", "validation_correct_ce_mass", "validation_error_fraction")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def reference_runs(directory):
    rows = read(directory / "image_boundary_fashion_steps_confirm.csv")
    rows += read(directory / "long_step_rates_fashion.csv")
    selected = [r for r in rows if r["method"] == "muon" and r["dataset"] == "fashion"
                and r["budget"] == "steps" and r["stage"] == "confirm"]
    refs = {(int(r["seed"]), float(r["lr"]), int(r["steps"])): r for r in selected}
    if set(refs) != set(product(SEEDS, RATES, SCHEDULES)) or len(selected) != 20:
        raise ValueError("Expected exactly 20 original Muon confirmation runs")
    return refs


def fixed_probe(data, split_path):
    import numpy as np
    with np.load(split_path) as saved:
        train_ids, val_ids = saved["train"], saved["validation"]
    positions = np.sort(np.random.Generator(np.random.PCG64(PANEL_SEED)).choice(
        len(train_ids), PANEL_SIZE, replace=False))
    original_ids = train_ids[positions]
    if len(np.unique(original_ids)) != PANEL_SIZE or np.intersect1d(original_ids, val_ids).size:
        raise ValueError("The training probe contains duplicate or validation IDs")
    digest = hashlib.sha256(original_ids.astype("<i8").tobytes()).hexdigest()
    pair = tuple(t[positions] for t in data["train"])
    return pair, digest


def evaluate(model, data, probe, original):
    import torch
    import torch.nn.functional as F
    _, _, tr = original.predict(model, probe)
    logits, y, val = original.predict(model, data["validation"])
    logits64, labels = torch.from_numpy(logits).double(), torch.from_numpy(y)
    losses = F.cross_entropy(logits64, labels, reduction="none")
    correct = logits64.argmax(1) == labels
    good_mass = losses[correct].sum().item() / len(y)
    bad_mass = losses[~correct].sum().item() / len(y)
    if abs(good_mass + bad_mass - val["ce"]) > 1e-12:
        raise ValueError("Loss decomposition differs from validation CE")
    return dict(train_ce=tr["ce"], train_accuracy=tr["accuracy"],
                validation_ce=val["ce"], validation_accuracy=val["accuracy"],
                validation_wrong_ce_mass=bad_mass, validation_correct_ce_mass=good_mass,
                validation_error_fraction=1-val["accuracy"])


def train_one(seed, lr, horizon, data, probe, panel_hash):
    import torch
    from image_lr_boundary import original, SHRINK

    torch.manual_seed(seed)
    model = original.base.FashionMLP()
    initial_hash = original.base.initial_fingerprint(model)
    optimizers, _ = original.build_optimizers(model, "muon", lr, SHRINK)
    generator = torch.Generator().manual_seed(seed + 100000)
    batch_digest = hashlib.sha256()
    first_hash = ""
    rows = []
    last_step = 0
    factor = 0.0
    for step in CHECKPOINTS:
        for completed in range(last_step, step):
            factor = original.base.schedule(completed / (horizon-1))
            indices, _, _ = original.one_update(model, optimizers, data, generator, factor)
            batch_digest.update(indices.numpy().tobytes())
            if completed == 0:
                first_hash = batch_digest.hexdigest()
        rows.append(dict(seed=seed, lr=lr, schedule_steps=horizon, step=step,
                         lr_factor=factor, train_probe_n=len(probe[1]),
                         validation_n=len(data["validation"][1]), train_probe_id_hash=panel_hash,
                         initial_hash=initial_hash, first_batch_hash=first_hash,
                         batch_hash=batch_digest.hexdigest(), **evaluate(model, data, probe, original)))
        last_step = step
    return rows


def index(raw, refs, *, complete):
    indexed = {}
    hashes = {}
    panel_hashes = set()
    seen_runs = {}
    for row in raw:
        seed, lr = int(row["seed"]), float(row["lr"])
        horizon, step = int(row["schedule_steps"]), int(row["step"])
        trial = (seed, lr, horizon)
        key = (*trial, step)
        if trial not in refs or step not in CHECKPOINTS or key in indexed:
            raise ValueError(f"Unexpected or duplicated record {key}")
        if int(row["train_probe_n"]) != PANEL_SIZE or int(row["validation_n"]) != 6000:
            raise ValueError(f"Unexpected panel size for {key}")
        panel_hashes.add(row["train_probe_id_hash"])
        if not all(math.isfinite(float(row[m])) for m in METRICS):
            raise ValueError(f"Nonfinite scores at {key}")
        ref = refs[trial]
        if row["initial_hash"] != ref["initial_hash"] or (step and row["first_batch_hash"] != ref["first_batch_hash"]):
            raise ValueError(f"Initialization or first batch differs from archive at {key}")
        prefix = hashes.setdefault((seed, step), row["batch_hash"])
        if prefix != row["batch_hash"]:
            raise ValueError(f"Differing sample streams at {key}")
        if step in SCHEDULES and row["batch_hash"] != refs[seed, lr, step]["batch_hash"]:
            raise ValueError(f"Differing sample stream from historical archive at {key}")
        if step == horizon:
            for field in ("validation_ce", "validation_accuracy"):
                if not math.isclose(float(row[field]), float(ref[field]), rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Mismatch in historical {field} at {key}")
        indexed[key] = row
        seen_runs.setdefault(trial, []).append(step)
    if raw and len(panel_hashes) != 1:
        raise ValueError("Training probe differs between configurations")
    if any(steps != list(CHECKPOINTS) for steps in seen_runs.values()):
        raise ValueError("Incomplete trajectory or unordered checkpoints")
    if complete and set(seen_runs) != set(refs):
        raise ValueError("All 20 complete trajectories are required")
    return indexed


def run(reference, output):
    import torch
    from image_lr_boundary import DATA, read_data

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    refs = reference_runs(reference)
    path = output / RAW_FILE
    rows = read(path) if path.exists() else []
    existing = index(rows, refs, complete=False)
    jobs = [job for job in product(SEEDS, RATES, SCHEDULES) if (*job, 20000) not in existing]
    if not jobs:
        return
    data = read_data("fashion", include_test=False)
    probe, panel_hash = fixed_probe(data, DATA["fashion"][1])
    for seed, lr, horizon in jobs:
        rows.extend(train_one(seed, lr, horizon, data, probe, panel_hash))
        index(rows, refs, complete=False)
        write(path, rows)
        print(f"{len(rows)//len(CHECKPOINTS)}/20 trajectories; seed={seed}, lr={lr}, schedule={horizon}", flush=True)


def estimate(values):
    if len(values) != len(SEEDS):
        raise ValueError("Intervals use all five independent seeds")
    avg = mean(values)
    margin = T975_DF4 * stdev(values) / math.sqrt(len(values))
    return dict(n=len(values), mean=avg, lower95=avg-margin, upper95=avg+margin,
                negative_seeds=sum(x < 0 for x in values), positive_seeds=sum(x > 0 for x in values))


def summarize(reference, output):
    data = index(read(output / RAW_FILE), reference_runs(reference), complete=True)
    summary, contrasts = [], []
    for metric in METRICS:
        def value(seed, lr, horizon, step):
            return float(data[seed, lr, horizon, step][metric])

        def add(contrast, lr, horizon, step, start, fn):
            contrasts.append(dict(contrast=contrast, metric=metric, lr=lr, schedule_steps=horizon,
                                  step_start=start, step=step, **estimate([fn(seed) for seed in SEEDS])))

        def rate_diff(seed, horizon, step):
            return value(seed, RATES[0], horizon, step) - value(seed, RATES[1], horizon, step)

        for step in CHECKPOINTS:
            for horizon in SCHEDULES:
                for lr in RATES:
                    values = [value(seed, lr, horizon, step) for seed in SEEDS]
                    summary.append(dict(lr=lr, schedule_steps=horizon, step=step, metric=metric,
                                        **estimate(values)))
                add("small_minus_large", "", horizon, step, "", lambda s: rate_diff(s, horizon, step))
            for lr in RATES:
                add("stretched_minus_short_tail", lr, "", step, "",
                    lambda s: value(s, lr, 20000, step)-value(s, lr, 3600, step))
            add("rate_difference_stretched_minus_short_tail", "", "", step, "",
                lambda s: rate_diff(s, 20000, step)-rate_diff(s, 3600, step))
        for horizon in SCHEDULES:
            for lr in RATES:
                add("end_minus_3600", lr, horizon, 20000, 3600,
                    lambda s: value(s, lr, horizon, 20000)-value(s, lr, horizon, 3600))
            add("rate_difference_end_minus_3600", "", horizon, 20000, 3600,
                lambda s: rate_diff(s, horizon, 20000)-rate_diff(s, horizon, 3600))
    write(output / "fashion_schedule_summary.csv", summary)
    write(output / "fashion_schedule_contrasts.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize"))
    parser.add_argument("--reference", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "fashion_schedule")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "run":
        run(args.reference, args.output)
    summarize(args.reference, args.output)
