"""Compare equal-length trial directions and independently trained Muon variants.

Run python source/momentum_steps.py in the report or extracted simulation folder.
The three learning rates are adjacent entries of the archived regression grid.
"""
import numpy as np

from check_regression import original_runs
from course_evidence import FIG, RESULT, write_table


def ns5(h):
    q = h / (np.linalg.norm(h) + 1e-7)
    for _ in range(5):
        gram = q @ q.T
        q = 3.4445*q + (-4.7750*gram + 2.0315*(gram @ gram)) @ q
    return q


def loss(w, x, y):
    return np.mean((x @ w.T - y)**2) / 2


def train(original, data, rate, beta, inspect=False):
    cov, target, initial, x, y, batches = data
    w = initial.copy()
    momentum = np.zeros_like(w)
    trials = []
    for t, indices in enumerate(batches):
        xb = x[indices]
        grad = (xb @ w.T - y[indices]).T @ xb / (w.shape[0]*len(indices))
        momentum = beta*momentum + (1-beta)*grad
        direction = ns5(beta*momentum + (1-beta)*grad)
        multiplier = .1 + .45*(1 + np.cos(np.pi*t/(len(batches)-1)))
        scale = rate*multiplier*.2*np.sqrt(max(w.shape))
        decayed = (1-original.SHRINK*multiplier)*w
        next_w = decayed - scale*direction
        if inspect and t > 0:  # At step 1 the momentum contains no earlier batches.
            raw = ns5(grad)
            raw *= np.linalg.norm(direction)/np.linalg.norm(raw)
            raw_w = decayed - scale*raw
            np.testing.assert_allclose(np.linalg.norm(next_w-decayed),
                                       np.linalg.norm(raw_w-decayed), rtol=1e-11)
            before = loss(w, x, y)
            after_momentum = loss(next_w, x, y)
            after_raw = loss(raw_w, x, y)
            trials.append(dict(step=t+1, loss_before=before, loss_momentum=after_momentum,
                               loss_batch=after_raw, momentum_better=int(after_momentum < after_raw)))
        w = next_w
    return original.excess(w, target, cov), trials


def run():
    original, baseline = original_runs()
    steps, ends = [], []
    for base in baseline:
        seed, k, locked = int(base["seed"]), int(base["condition"]), float(base["rate"])
        assert locked == .1
        data = original.regression(seed, k)
        for rate in (.03, .1, .3):
            raw, _ = train(original, data, rate, 0)
            mom, trials = train(original, data, rate, .95, inspect=(rate==locked))
            if rate == locked:
                np.testing.assert_allclose(mom, float(base["base_risk"]), rtol=1e-8, atol=1e-12)
            steps.extend(dict(seed=seed, condition=k, rate=rate, **r) for r in trials)
            ends.append(dict(seed=seed, condition=k, rate=rate, risk_momentum=mom,
                             risk_batch=raw, paired_ratio=mom/raw))
    assert len(steps) == 36*95 and len(ends) == 36*3
    RESULT.mkdir(exist_ok=True)
    write_table("momentum_trials.csv", steps)
    write_table("momentum_endpoints.csv", ends)
    return steps, ends


if __name__ == "__main__":
    from plot_momentum import figures
    FIG.mkdir(exist_ok=True)
    figures(*run())
