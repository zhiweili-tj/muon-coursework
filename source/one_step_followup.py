"""Change one equal-length Muon direction and follow the two resulting paths.

For each archived momentum trajectory (beta .95, peak lr .1) start separate
branches at updates 33, 49 and 65. At the specified update only, replace the
direction with NS5 of the current batch gradient, scaled to the length of the
scheduled direction. The common momentum buffer still observes that gradient.
Both paths subsequently use ordinary Muon with their own gradients and the
same batches, decay and schedule. The intervention counts as update 1.

Write raw fork/checkpoint results, within-seed averages and summaries across
12 seeds. The denominator for a relative change is the baseline metric just
before the fork, held fixed across later checkpoints. All comparisons are
paired and each fork is separately initialized on the unmodified trajectory.

From the extracted simulation archive: python source/one_step_followup.py
"""
import csv
from collections import defaultdict
from statistics import mean

import numpy as np

from check_regression import original_runs
from direction_linesearch import RESULTS, save
from momentum_steps import loss, ns5


FORKS = (33, 49, 65)
HORIZONS = (1, 4, 16, 32)


def batch_gradient(w, x, y, ids):
    xb = x[ids]
    return (xb @ w.T - y[ids]).T @ xb / (w.shape[0] * len(ids))


def replay_forks(original, base, archived_trials):
    seed = int(base["seed"])
    condition = int(base["condition"])
    rate = float(base["rate"])
    assert rate == .1
    cov, target, initial, x, y, batches = original.regression(seed, condition)
    reference = original.path("Muon", rate, initial, x, y, batches)
    np.testing.assert_allclose(original.excess(reference[-1], target, cov),
                               float(base["base_risk"]), rtol=1e-8, atol=1e-12)
    schedule = .1 + .45 * (1 + np.cos(np.pi * np.arange(len(batches)) / (len(batches) - 1)))
    scales = rate * schedule * .2 * np.sqrt(max(initial.shape))
    shrink = 1 - original.SHRINK * schedule

    # Recover the common buffer at each fork from the archived baseline path.
    history = np.zeros_like(initial)
    records = []
    for t, ids in enumerate(batches):
        gradient = batch_gradient(reference[t], x, y, ids)
        history = .95 * history + .05 * gradient
        fork = t + 1
        if fork not in FORKS:
            continue
        direction = ns5(.95 * history + .05 * gradient)
        alternative = ns5(gradient)
        alternative *= np.linalg.norm(direction) / np.linalg.norm(alternative)
        np.testing.assert_allclose(np.linalg.norm(alternative), np.linalg.norm(direction), rtol=1e-12)
        z = shrink[t] * reference[t]
        np.testing.assert_allclose(z - scales[t] * direction, reference[fork], rtol=1e-10, atol=1e-12)
        w = z - scales[t] * alternative
        archived = archived_trials[seed, condition, fork]
        start_loss = loss(reference[t], x, y)
        start_risk = original.excess(reference[t], target, cov)
        np.testing.assert_allclose([start_loss, loss(reference[fork], x, y), loss(w, x, y)],
                                   [float(archived[col]) for col in ("loss_before", "loss_momentum", "loss_batch")],
                                   rtol=1e-8, atol=1e-12)
        buffer = history.copy()
        for step in range(fork, len(batches) + 1):
            if step != fork:
                j = step - 1
                g = batch_gradient(w, x, y, batches[j])
                buffer = .95 * buffer + .05 * g
                w = shrink[j] * w - scales[j] * ns5(.95 * buffer + .05 * g)
            horizon = step - fork + 1
            if horizon not in HORIZONS and step != len(batches):
                continue
            ref_loss = loss(reference[step], x, y)
            branch_loss = loss(w, x, y)
            ref_risk = original.excess(reference[step], target, cov)
            branch_risk = original.excess(w, target, cov)
            records.append(dict(seed=seed, condition=condition, fork=fork, step=step, horizon=horizon,
                                loss_before=start_loss, loss_reference=ref_loss, loss_branch=branch_loss,
                                loss_gain_pct=100 * (ref_loss - branch_loss) / start_loss,
                                risk_before=start_risk, risk_reference=ref_risk, risk_branch=branch_risk,
                                risk_gain_pct=100 * (ref_risk - branch_risk) / start_risk))
    return records


def summarize(records, final_step):
    groups = defaultdict(list)
    for row in records:
        checkpoints = []
        if row["horizon"] in HORIZONS:
            checkpoints.append(str(row["horizon"]))
        if row["step"] == final_step:
            checkpoints.append("final")
        for checkpoint in checkpoints:
            for condition in ("all", str(row["condition"])):
                groups[condition, checkpoint, row["seed"]].append(row)
    by_seed = []
    for (condition, checkpoint, seed), group in sorted(groups.items()):
        assert len(group) == (9 if condition == "all" else 3)
        by_seed.append(dict(condition=condition, checkpoint=checkpoint, seed=seed, forks=len(group),
                            loss_gain_pct=mean(r["loss_gain_pct"] for r in group),
                            risk_gain_pct=mean(r["risk_gain_pct"] for r in group),
                            loss_positive_forks=sum(r["loss_gain_pct"] > 0 for r in group),
                            risk_positive_forks=sum(r["risk_gain_pct"] > 0 for r in group)))
    summaries = []
    for condition in ("all", *map(str, sorted({r["condition"] for r in records}))):
        for checkpoint in (*map(str, HORIZONS), "final"):
            subset = [r for r in by_seed if r["condition"] == condition and r["checkpoint"] == checkpoint]
            assert len({r["seed"] for r in subset}) == len(subset) == 12
            summary = dict(condition=condition, checkpoint=checkpoint, seeds=len(subset),
                           forks=sum(r["forks"] for r in subset))
            for metric in ("loss", "risk"):
                values = [r[f"{metric}_gain_pct"] for r in subset]
                q1, median, q3 = np.quantile(values, [.25, .5, .75])
                summary.update({f"{metric}_q1_pct": q1, f"{metric}_median_pct": median,
                                f"{metric}_q3_pct": q3, f"{metric}_positive_seeds": sum(v > 0 for v in values),
                                f"{metric}_positive_forks": sum(r[f"{metric}_positive_forks"] for r in subset)})
            summaries.append(summary)
    return by_seed, summaries


def main():
    original, archived = original_runs()
    assert original.STEPS == 96
    with (RESULTS / "momentum_trials.csv").open(encoding="utf-8-sig", newline="") as stream:
        trials = {(int(r["seed"]), int(r["condition"]), int(r["step"])): r for r in csv.DictReader(stream)}
    records = [row for baseline in archived for row in replay_forks(original, baseline, trials)]
    assert len({(r["seed"], r["condition"], r["fork"]) for r in records}) == 108
    assert len(records) == len({(r["seed"], r["condition"], r["fork"], r["step"]) for r in records}) == 504
    by_seed, summaries = summarize(records, original.STEPS)
    save("one_step_followup_forks.csv", records)
    save("one_step_followup_seeds.csv", by_seed)
    save("one_step_followup_summary.csv", summaries)
    for s in summaries:
        if s["condition"] == "all":
            print(f'{s["checkpoint"]:>5}: full-loss gain {s["loss_median_pct"]:.4f}% '
                  f'({s["loss_positive_seeds"]}/12 seeds positive), '
                  f'population risk gain {s["risk_median_pct"]:.4f}% '
                  f'({s["risk_positive_seeds"]}/12 seeds positive)')


if __name__ == "__main__":
    main()
