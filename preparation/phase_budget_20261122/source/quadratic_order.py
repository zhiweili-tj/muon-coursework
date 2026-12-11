"""Synthetic timing experiment with fixed step multisets and additive gradient noise."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
T = 1200
H = np.array([0.25, 1., 4., 16.])
X0 = np.ones(len(H))
BASE = .0025
LARGE = .02
SEEDS = np.arange(73101, 73101 + 2048)
SIGMAS = (0., .5, 1.)
NAMES = ('early', 'middle', 'late', 'uniform')


def schedule(name):
    eta = np.full(T, BASE)
    slots = np.arange(1, 121)
    if name == 'uniform':
        enabled = (slots % 3 == 2)
    else:
        phase = NAMES.index(name)
        enabled = (slots > phase * 40) & (slots <= (phase + 1) * 40)
    eta[slots[enabled] * 10 - 1] = LARGE
    return eta


def write(out, name, rows):
    with (out / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def theory(eta):
    # Gaussian independence leaves the covariance diagonal in this eigenbasis.
    means = np.empty((T + 1, len(H)))
    variance = np.empty_like(means)
    means[0], variance[0] = X0, 0.
    for step, rate in enumerate(eta):
        factor = 1 - rate * H
        means[step+1] = factor * means[step]
        variance[step+1] = factor**2 * variance[step] + rate**2
    # Each row is the final expected risk caused by exactly that update's noise.
    suffix = np.ones(len(H))
    impulses = np.empty(T)
    for step in range(T-1, -1, -1):
        rate = eta[step]
        impulses[step] = .5 * np.sum(H * rate**2 * suffix**2)
        suffix *= 1 - rate * H
    bias = .5 * np.sum(H * means**2, axis=1)
    noise = .5 * np.sum(H * variance, axis=1)
    np.testing.assert_allclose(noise[-1], impulses.sum(), rtol=1e-12)
    return means, variance, bias, noise, impulses


def simulate(draws, eta):
    # The random perturbation only: the exact deterministic trajectory is added
    # back when forming the risk at different noise amplitudes.
    perturbation = np.zeros((len(draws), len(H)))
    for step, rate in enumerate(eta):
        perturbation = (1 - rate * H) * perturbation - rate * draws[:, step, :]
    return perturbation


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    draws = np.stack([np.random.default_rng(seed).standard_normal((T, len(H))) for seed in SEEDS])
    schedules, curves, contributions, seeds, summary, contrasts = [], [], [], [], [], []
    det, terminal = {}, {}
    for name in NAMES:
        eta = schedule(name)
        np.testing.assert_array_equal(np.sort(eta), np.sort(schedule('early')))
        means, variances, bias, noise, impulses = theory(eta)
        det[name] = means[-1]
        perturbation = simulate(draws, eta)
        full = np.tile(X0, (8, 1))
        for i, rate in enumerate(eta):
            full -= rate * (H * full + draws[:8, i, :])
        np.testing.assert_allclose(full, means[-1] + perturbation[:8], rtol=1e-12, atol=1e-14)
        for step, rate in enumerate(eta, 1):
            schedules.append(dict(schedule=name, step=step, rate=rate))
            contributions.append(dict(schedule=name, step=step, terminal_variance_risk=impulses[step-1]))
        for step in range(T+1):
            curves.append(dict(schedule=name, step=step, bias_risk=bias[step], unit_noise_risk=noise[step]))
        for sigma in SIGMAS:
            coords = means[-1] + sigma * perturbation
            samples = .5 * np.sum(H * coords**2, axis=1)
            if sigma == 1.:
                terminal[name] = samples
            risk = bias[-1] + sigma**2 * noise[-1]
            # Exact variance of the quadratic risk for independent Gaussian coordinates.
            var = sigma**2 * variances[-1]
            exact_se = np.sqrt(np.sum(H**2 * (.5*var**2 + means[-1]**2*var)) / len(SEEDS))
            mc, se = samples.mean(), samples.std(ddof=1)/np.sqrt(len(samples))
            summary.append(dict(schedule=name, sigma=sigma, n=len(SEEDS), exact_risk=risk,
                                bias_risk=bias[-1], noise_risk=sigma**2*noise[-1],
                                mc_mean=mc, mc_se=se, mc_ci_low=mc-student.ppf(.975,len(SEEDS)-1)*se,
                                mc_ci_high=mc+student.ppf(.975,len(SEEDS)-1)*se, exact_mc_se=exact_se))
            for seed, loss in zip(SEEDS, samples):
                seeds.append(dict(schedule=name, sigma=sigma, seed=seed, terminal_risk=loss))
    for name in NAMES:
        delta = terminal[name] - terminal['early']
        half_width = student.ppf(.975,len(SEEDS)-1) * delta.std(ddof=1) / np.sqrt(len(SEEDS))
        contrast = next(r['exact_risk'] for r in summary if r['sigma']==1 and r['schedule']==name)
        first = next(r['exact_risk'] for r in summary if r['sigma']==1 and r['schedule']=='early')
        contrasts.append(dict(schedule=name, control='early', sigma=1., exact_difference=contrast-first,
                              paired_mean=delta.mean(), paired_ci_low=delta.mean()-half_width,
                              paired_ci_high=delta.mean()+half_width))
    det_error = max(np.max(np.abs(v-det['early'])) for v in det.values())
    assert det_error < 1e-12
    for name, rows in [('schedules',schedules), ('curves',curves), ('noise_origins',contributions),
                       ('per_seed',seeds), ('summary',summary), ('contrasts',contrasts)]:
        write(out,name,rows)
    checks = dict(steps=T, large_steps=40, base_steps=1160, base_rate=BASE, large_rate=LARGE,
                  spectrum=H.tolist(), start=X0.tolist(), seeds=[int(SEEDS[0]),int(SEEDS[-1])],
                  paths=len(SEEDS), max_noiseless_coordinate_discrepancy=det_error,
                  unit_normal_draws_shared_across_schedules=True, noise_scales=list(SIGMAS),
                  covariance_vs_impulse_checks_passed=True, direct_trajectories_checked_per_schedule=8)
    (out/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(dict(checks=checks, paired=contrasts),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'quadratic_order')
    run(parser.parse_args().output)
