"""Compare frozen zero- and 40-check policies at the same CPU wall-time limit.

In the extracted simulation package, with archived IDX data installed:
    python source/equal_time_checks.py --train
Recompute the tables from the distributed raw records:
    python source/equal_time_checks.py
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from heldout_check_cost import DATASETS, METHODS, POLICIES, config, reference_text, save

ROOT = Path(__file__).resolve().parents[1]
RECIPES = {
    "mnist": "supplement_plan_20261115/results/transfer_mnist",
    "fashion": "next_research_20261114/results",
}


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def fixed_limits(reference):
    # Only the archived late-arm times enter the budget, no validation metrics.
    values = defaultdict(list)
    for r in reference:
        if r["policy"] == "late":
            values[r["dataset"], r["method"]].append(float(r["train_seconds"]))
    assert len(values) == 4 and all(len(v) == 6 for v in values.values())
    return {group: math.ceil(100 * 1.5 * median(v)) / 100 for group,v in values.items()}


def design(ds, seeds):
    # Four Williams sequences balance position and predecessor within a cycle.
    # Complementary extra two sequences balance positions across methods.
    rng = random.Random(803513 + DATASETS.index(ds))
    policies = list(POLICIES)
    rng.shuffle(policies)
    square = ((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1))
    groups = []
    for m,method in enumerate(METHODS):
        shuffled = list(seeds)
        rng.shuffle(shuffled)
        for i,seed in enumerate(shuffled):
            sequence = square[(i+2*m) % 4]
            groups.append((seed,method,[policies[n] for n in sequence]))
    rng.shuffle(groups)
    for block,(seed,method,order) in enumerate(groups,1):
        for pos,policy in enumerate(order,1):
            yield block,pos,seed,method,policy


def trial(engine, phase, torch, ds, data, spec, seed, method, policy, limit):
    torch.manual_seed(seed)
    model = engine.base.FashionMLP()
    init = engine.base.initial_fingerprint(model)
    opts,_ = engine.build_optimizers(model, method, spec["hidden_lr"], spec["rho"])
    hidden = [p for name,p in model.named_parameters() if name in phase.previous.HIDDEN]
    rng = torch.Generator().manual_seed(seed + 100000)
    digest = hashlib.sha256()
    first = prefix = ""
    steps = decisions = 0
    stop = started = perf_counter()
    while stop - started < limit:
        previous_stop = stop
        steps += 1
        slot = steps // 10
        active = steps <= 1200 and steps % 10 == 0 and phase.scheduled(policy, slot)
        if active:
            old = [p.detach().clone() for p in hidden]
        factor = engine.base.schedule((steps-1)/3599)
        indices,_,_ = engine.one_update(model, opts, data, rng, factor)
        if active:
            ib = phase.draw_b(len(data["train"][1]), indices, seed, slot)
            aa = tuple(x[indices] for x in data["train"])
            bb = tuple(x[ib] for x in data["train"])
            phase.previous.score_and_apply(model, hidden, old, 1-factor*spec["rho"],
                                          aa, bb, "both1", check_grads=decisions==0)
            decisions += 1
        digest.update(indices.numpy().tobytes())
        if steps == 1:
            first = digest.hexdigest()
        if steps == 1200:
            prefix = digest.hexdigest()
        # CPU tensor operations complete synchronously. One common timer includes
        # sampling, the optimizer, checking, hashes, and all other loop work.
        stop = perf_counter()
    val_start = perf_counter()
    _,_,metrics = engine.predict(model, data["validation"])
    val_seconds = perf_counter() - val_start
    return dict(dataset=ds,method=method,seed=seed,policy=policy,limit_seconds=limit,
                train_seconds=stop-started,overshoot_seconds=stop-started-limit,
                last_step_seconds=stop-previous_stop,steps=steps,decision_events=decisions,
                extra_forwards=5*decisions,extra_hidden_backward_passes=2*decisions,
                first_batch_hash=first,first_1200_batches_hash=prefix,
                full_batch_hash=digest.hexdigest(),initialization=init,
                validation_ce=metrics["ce"],validation_accuracy=metrics["accuracy"],
                validation_seconds=val_seconds,test_accessed=False)


def train(out):
    import torch
    from image_lr_boundary import original, read_data
    sys.path.insert(0, str(ROOT/"preparation/phase_budget_20261122/source"))
    import train_phase as phase
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds,_ = config()
    limits = fixed_limits(read(ROOT/"results/heldout_check_runs.csv"))
    out.mkdir(parents=True, exist_ok=True)
    results = out/"equal_time_check_runs.csv"
    rows = read(results) if results.is_file() else []
    done = {(r["dataset"],r["method"],int(r["seed"]),r["policy"]) for r in rows}
    assert len(done) == len(rows)
    for ds in DATASETS:
        data = read_data(ds, include_test=False)
        spec = json.loads(reference_text(RECIPES[ds]+"/frozen_configs.json"))["selected"]["steps"]
        # The discarded models warm the optimizer and Armijo kernels before timing.
        with TemporaryDirectory(dir=out) as scratch:
            for m in METHODS:
                phase.trial(Path(scratch), original, data, spec[m], ds, 79531, m, "early", 50)
        for block,pos,seed,m,pol in design(ds,seeds[ds]):
            if (ds,m,seed,pol) in done:
                continue
            row = trial(original,phase,torch,ds,data,spec[m],seed,m,pol,limits[ds,m])
            row.update(block=block, position_in_block=pos)
            rows.append(row)
            save(results,rows)
            print(f"{len(rows)}/96 {ds} {seed} {m} {pol}: {row['steps']} steps / {row['decision_events']} checks",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    location = args.output or (ROOT/"reproduced/equal_time_checks" if args.train else ROOT/"results")
    if args.train:
        train(location)
    from summarize_equal_time_checks import summarize
    summarize(location, ROOT/"results")
