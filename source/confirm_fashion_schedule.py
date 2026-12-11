"""Frozen 2026-12-01 confirmation of the Fashion-MNIST schedule interaction.

Six new training seeds, both original Muon rates and both original schedules,
20,000 identical minibatches within a seed. The fixed primary contrast is
(long small - long large) - (short-tail small - short-tail large), measured in
end-of-training validation cross-entropy. The prior result predicts a negative
contrast. The two single-rate schedule effects and the two within-schedule rate
effects are descriptive secondary contrasts. No pooling with the exploratory
seeds, no official test data, tuning, or intermediate outcome-based stopping.

In an extracted simulation package with the original Fashion training IDX files:
  python source/confirm_fashion_schedule.py run --output reproduced/fashion_confirm
To reconstruct the contrasts and intervals from included endpoint records:
  python source/confirm_fashion_schedule.py summarize --output reproduced/fashion_confirm
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import math
from pathlib import Path
from statistics import mean, stdev

from fashion_schedule_trajectory import RATES, SCHEDULES, fixed_probe, read, train_one, write

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(621201, 621207))
T_DF5 = 2.570581835636305
END = 20000
PREFIX = "fashion_schedule_confirm"
INPUT_HASHES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
}
SPLIT_SHA256 = "341649d2fbf733a11e92faef786ae5a5c505fbb451d1be3d74347e626bb51f72"


def setup_worker():
    import torch
    from image_lr_boundary import DATA, read_data

    global data, probe, panel_hash
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder, split = DATA["fashion"]
    for name, expected in INPUT_HASHES.items():
        if hashlib.md5((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected training IDX data: {name}")
    if hashlib.sha256(split.read_bytes()).hexdigest() != SPLIT_SHA256:
        raise ValueError("Unexpected train/validation split")
    data = read_data("fashion", include_test=False)
    probe, panel_hash = fixed_probe(data, split)


def endpoint(trial):
    seed, lr, schedule = trial
    row = train_one(seed, lr, schedule, data, probe, panel_hash)[-1]
    return dict(dataset="fashion", method="muon", split_sha256=SPLIT_SHA256, **row)


def key(row):
    return int(row["seed"]), float(row["lr"]), int(row["schedule_steps"])


def index(rows, *, complete):
    expected = set(product(SEEDS, RATES, SCHEDULES))
    indexed = {key(row): row for row in rows}
    if len(indexed) != len(rows) or not indexed.keys() <= expected:
        raise ValueError("Duplicate or unplanned configuration")
    if complete and indexed.keys() != expected:
        raise ValueError("All six seeds and four conditions are required")
    for row in rows:
        if (int(row["step"]) != END or int(row["validation_n"]) != 6000
                or row["dataset"] != "fashion" or row["method"] != "muon"
                or row["split_sha256"] != SPLIT_SHA256
                or not math.isfinite(float(row["validation_ce"]))):
            raise ValueError(f"Invalid endpoint: {key(row)}")
    if rows and len({r["train_probe_id_hash"] for r in rows}) != 1:
        raise ValueError("Variable training probe")
    for seed in SEEDS:
        group = [r for r in rows if int(r["seed"]) == seed]
        for field in ("initial_hash", "first_batch_hash", "batch_hash"):
            if group and len({r[field] for r in group}) != 1:
                raise ValueError(f"Unmatched {field} for seed {seed}")
    return indexed


def run(out, workers):
    path = out / f"{PREFIX}_runs.csv"
    rows = read(path) if path.exists() else []
    done = index(rows, complete=False)
    jobs = [j for j in product(SEEDS, RATES, SCHEDULES) if j not in done]
    if jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=setup_worker) as pool:
            for row in pool.map(endpoint, jobs):
                rows.append(row)
                index(rows, complete=False)
                write(path, sorted(rows, key=key))
                print(f"{len(rows)}/24 completed: {key(row)}", flush=True)
    return rows


def summarize(rows, out):
    table = index(rows, complete=True)
    pairs = []
    for seed in SEEDS:
        small, large = RATES
        short, long = SCHEDULES
        def ce(lr, schedule):
            return float(table[seed, lr, schedule]["validation_ce"])
        short_gap = ce(small, short) - ce(large, short)
        long_gap = ce(small, long) - ce(large, long)
        pairs.append(dict(seed=seed, interaction=long_gap-short_gap,
                          gap_short=short_gap, gap_long=long_gap,
                          small_long_minus_short=ce(small, long)-ce(small, short),
                          large_long_minus_short=ce(large, long)-ce(large, short)))
    write(out / f"{PREFIX}_pairs.csv", pairs)
    stats = []
    for metric in ("interaction", "gap_short", "gap_long",
                   "small_long_minus_short", "large_long_minus_short"):
        values = [row[metric] for row in pairs]
        avg = mean(values)
        margin = T_DF5 * stdev(values) / math.sqrt(len(values))
        stats.append(dict(contrast=metric, n=len(values), mean=avg, lower95=avg-margin,
                          upper95=avg+margin, negative_seeds=sum(v < 0 for v in values),
                          positive_seeds=sum(v > 0 for v in values)))
    write(out / f"{PREFIX}_summary.csv", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize"))
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced" / "fashion_confirm")
    parser.add_argument("--records", type=Path, default=ROOT / "results" / f"{PREFIX}_runs.csv",
                        help="Input endpoints for summarize.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = run(args.output, args.workers) if args.action == "run" else read(args.records)
    summarize(raw, args.output)
