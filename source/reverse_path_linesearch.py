"""Compare exact nonnegative one-step searches along the no-momentum trajectory.

Run python source/reverse_path_linesearch.py from an unpacked simulation package.
Train each seed-condition trajectory at peak lr .1, beta=0 for 96 updates. A
separate beta=.95 buffer observes its mini-batch gradients starting at update 1
but never changes the trajectory. Compare the two resulting directions on the
full training loss at steps 33--96, after applying common weight decay.
"""
import csv
from collections import defaultdict

import numpy as np

from check_regression import original_runs
from direction_linesearch import RESULTS, line_search, save
from momentum_steps import ns5


def paired_steps(original, seed, condition, rate, expected_risk):
    cov, target, initial, x, y, batches = original.regression(seed, condition)
    w = initial.copy()
    history = np.zeros_like(w)
    beta = .95
    rows = []
    for t, indices in enumerate(batches):
        xb = x[indices]
        gradient = (xb @ w.T - y[indices]).T @ xb / (len(indices)*w.shape[0])
        history = beta*history + (1-beta)*gradient
        batch_q = ns5(gradient)
        multiplier = .1 + .45*(1 + np.cos(np.pi*t/(len(batches)-1)))
        step = rate*multiplier*.2*np.sqrt(max(w.shape))
        z = (1-original.SHRINK*multiplier)*w
        if t+1 >= 33:
            momentum_q = ns5(beta*history + (1-beta)*gradient)
            # Match the length of this trajectory's native direction for the
            # scheduled-step comparison. Scaling a nonzero ray by a positive
            # number has no effect on its exact minimum.
            momentum_q *= np.linalg.norm(batch_q) / np.linalg.norm(momentum_q)
            residual = x @ z.T - y
            start_loss = np.mean(residual**2) / 2
            mom = line_search(z, x, y, residual, momentum_q, step)
            batch = line_search(z, x, y, residual, batch_q, step)
            row = dict(seed=seed, condition=condition, rate=rate, step=t+1,
                       scheduled_step=step, loss_at_shrunken_weights=start_loss)
            for label, result in (("momentum", mom), ("batch", batch)):
                row.update({f"{label}_{name}": value for name, value in result.items()})
            row["relative_excess"] = (mom["best_loss"] - batch["best_loss"]) / start_loss
            rows.append(row)
        w = z - step*batch_q
    risk = original.excess(w, target, cov)
    np.testing.assert_allclose(risk, expected_risk, rtol=1e-8, atol=1e-12)
    return rows, risk


def run():
    original, baseline = original_runs()
    with (RESULTS / "momentum_endpoints.csv").open(encoding="utf-8-sig", newline="") as f:
        expected = {(int(r["seed"]), int(r["condition"])): float(r["risk_batch"])
                    for r in csv.DictReader(f) if float(r["rate"]) == .1}
    assert len(expected) == len(baseline) == 36
    records = []
    seeds = []
    groups = defaultdict(list)
    for base in baseline:
        seed, condition, rate = int(base["seed"]), int(base["condition"]), float(base["rate"])
        assert rate == .1
        old_risk = expected[seed, condition]
        rows, risk = paired_steps(original, seed, condition, rate, old_risk)
        assert len(rows) == 64
        records.extend(rows)
        diffs = np.array([r["momentum_best_loss"] - r["batch_best_loss"] for r in rows])
        seed_row = dict(seed=seed, condition=condition, steps=len(rows),
                        momentum_wins=int(np.sum(diffs < -1e-14)),
                        batch_wins=int(np.sum(diffs > 1e-14)), ties=int(np.sum(np.abs(diffs)<=1e-14)),
                        relative_excess_mean=np.mean([r["relative_excess"] for r in rows]),
                        absolute_excess_mean=np.mean(diffs),
                        archived_endpoint=old_risk, replay_endpoint=risk)
        seeds.append(seed_row)
        groups[condition].append(seed_row)
    summary = []
    for condition, seed_rows in sorted(groups.items()):
        values = [r["relative_excess_mean"] for r in seed_rows]
        q1, median, q3 = np.quantile(values, [.25, .5, .75])
        summary.append(dict(condition=condition, seeds=len(values), comparisons=sum(r["steps"] for r in seed_rows),
                            momentum_wins=sum(r["momentum_wins"] for r in seed_rows),
                            batch_wins=sum(r["batch_wins"] for r in seed_rows),
                            ties=sum(r["ties"] for r in seed_rows),
                            relative_excess_q1=q1, relative_excess_median=median, relative_excess_q3=q3))
    assert len(records) == 2304
    save("reverse_path_steps.csv", records)
    save("reverse_path_seeds.csv", seeds)
    save("reverse_path_summary.csv", summary)


if __name__ == "__main__":
    run()
