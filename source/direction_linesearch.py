"""Exact one-step line searches on the archived Muon matrix-regression paths.

Run python source/direction_linesearch.py in the extracted simulation package.
The search uses all training examples for diagnosis; the archived trajectories
always continue with their scheduled Muon updates.
"""
import csv
from pathlib import Path

import numpy as np

from check_regression import original_runs
from momentum_steps import ns5, loss as training_loss


RESULTS = Path(__file__).resolve().parents[1] / "results"


def line_search(z, x, y, residual, q, scheduled_step):
    projected = x @ q.T
    slope = np.mean(residual * projected)
    curvature = np.mean(projected**2)
    # A flat ray leaves the loss unchanged, so choose its shortest minimizer.
    best_step = max(0.0, slope) / curvature if curvature > 0 else 0.0
    scheduled_loss = training_loss(z - scheduled_step*q, x, y)
    best_loss = training_loss(z - best_step*q, x, y)
    predicted_loss = np.mean(residual**2)/2 - slope*best_step + curvature*best_step**2/2
    np.testing.assert_allclose(best_loss, predicted_loss, rtol=1e-12, atol=1e-14)
    assert best_loss <= min(scheduled_loss, np.mean(residual**2)/2) + 1e-14
    return dict(slope=slope, curvature=curvature, best_step=best_step,
                scheduled_loss=scheduled_loss, best_loss=best_loss)


def replay(original, base, archived_trials):
    seed, condition, rate = int(base["seed"]), int(base["condition"]), float(base["rate"])
    assert rate == .1
    cov, target, w0, x, y, batches = original.regression(seed, condition)
    weights = original.path("Muon", rate, w0, x, y, batches)
    np.testing.assert_allclose(original.excess(weights[-1], target, cov), float(base["base_risk"]),
                               rtol=1e-8, atol=1e-12)
    for t in range(1, len(batches)):
        w, next_w = weights[t:t+2]
        multiplier = .1 + .45*(1 + np.cos(np.pi*t/(len(batches)-1)))
        step = rate*multiplier*.2*np.sqrt(max(w.shape))
        z = (1 - original.SHRINK*multiplier)*w
        residual = x @ z.T - y
        # Obtain the actual momentum direction from the archived parameter update.
        momentum_q = (z - next_w)/step
        xb, yb = x[batches[t]], y[batches[t]]
        gradient = (xb @ w.T - yb).T @ xb / (w.shape[0]*len(xb))
        batch_q = ns5(gradient)
        batch_q *= np.linalg.norm(momentum_q)/np.linalg.norm(batch_q)
        mom = line_search(z, x, y, residual, momentum_q, step)
        batch = line_search(z, x, y, residual, batch_q, step)
        archived = archived_trials[(seed, condition, t+1)]
        np.testing.assert_allclose(
            [mom["scheduled_loss"], batch["scheduled_loss"], training_loss(w, x, y)],
            [float(archived[key]) for key in ("loss_momentum", "loss_batch", "loss_before")],
            rtol=1e-10, atol=1e-13)
        assert (mom["scheduled_loss"] < batch["scheduled_loss"]) == bool(int(archived["momentum_better"]))
        row = dict(seed=seed, condition=condition, rate=rate, step=t+1,
                   scheduled_step=step, loss_at_shrunken_weights=np.mean(residual**2)/2)
        for label, result in (("momentum", mom), ("batch", batch)):
            row.update({f"{label}_{key}": value for key, value in result.items()})
        yield row


def summarize(rows):
    for lo, hi in ((2, 32), (33, 96)):
        for condition in sorted({r["condition"] for r in rows}):
            group = [r for r in rows if r["condition"] == condition and lo <= r["step"] <= hi]
            summary = dict(condition=condition, first_step=lo, last_step=hi, comparisons=len(group))
            seeds = sorted({r["seed"] for r in group})
            for metric in ("scheduled_loss", "best_loss"):
                # Directly evaluated losses within 1e-14 count as tied.
                diffs = np.array([r[f"momentum_{metric}"]-r[f"batch_{metric}"] for r in group])
                wins = diffs < -1e-14
                seed_fractions = [wins[[r["seed"] == seed for r in group]].mean() for seed in seeds]
                summary[f"{metric}_momentum_wins"] = int(wins.sum())
                summary[f"{metric}_ties"] = int((np.abs(diffs)<=1e-14).sum())
                summary[f"{metric}_median_seed_win_fraction"] = np.median(seed_fractions)
            for label in ("momentum", "batch"):
                summary[f"{label}_zero_steps"] = sum(r[f"{label}_best_step"] == 0 for r in group)
                summary[f"{label}_scheduled_increases_loss"] = sum(
                    r[f"{label}_scheduled_loss"] > r["loss_at_shrunken_weights"] + 1e-14 for r in group)
            yield summary


def save(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run():
    original, baselines = original_runs()
    with (RESULTS/"momentum_trials.csv").open(encoding="utf-8-sig", newline="") as stream:
        archived = {(int(r["seed"]), int(r["condition"]), int(r["step"])): r
                    for r in csv.DictReader(stream)}
    rows = [row for base in baselines for row in replay(original, base, archived)]
    assert len(archived) == len(rows) == 3420
    summary = list(summarize(rows))
    late = [s for s in summary if s["first_step"] == 33]
    assert sum(s["comparisons"] for s in late) == 2304
    assert sum(s["scheduled_loss_momentum_wins"] for s in late) == 4
    save("direction_linesearch_steps.csv", rows)
    save("direction_linesearch_summary.csv", summary)


if __name__ == "__main__":
    run()
