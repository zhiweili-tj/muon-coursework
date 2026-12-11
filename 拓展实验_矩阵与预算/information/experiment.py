"""Fit noisy-hint decision rules on development endpoints; reuse them on independent seeds."""
from pathlib import Path
import csv

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
DOMAINS = ('mnist', 'fashion')
METHODS = ('adamw', 'muon')
ACTIONS = ('early', 'middle', 'late', 'uniform', 'rank_high', 'rank_low', 'random_clock')
GRID = np.round(np.linspace(.5, 1., 51), 2)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def write(name, rows):
    with (ROOT / name).open('w', encoding='utf-8', newline='') as fp:
        output = csv.DictWriter(fp, fieldnames=tuple(rows[0]))
        output.writeheader()
        output.writerows(rows)


def load_cube(rows, cohort, count):
    rows = [row for row in rows if row['cohort'] == cohort]
    lookup = {(row['dataset'], row['method'], row['policy'], int(row['seed'])):
              float(row['validation_ce']) for row in rows}
    assert len(lookup) == len(rows) == 4 * len(ACTIONS) * count
    seeds = [sorted({key[-1] for key in lookup if key[0] == d}) for d in DOMAINS]
    assert all(len(batch) == count for batch in seeds)
    # domain x seed x optimizer x action; optimizers and actions paired within seed
    data = np.array([[[[lookup[d, m, a, s] for a in ACTIONS] for m in METHODS]
                      for s in batch] for d, batch in zip(DOMAINS, seeds)])
    return data, seeds


def channel(rho):
    return np.array([[rho, 1-rho], [1-rho, rho]])


def fit_policy(regret, reliability):
    """Minimize max-domain regret for one known optimizer. Two action simplexes."""
    n = len(ACTIONS)
    if reliability == 1.:
        return np.eye(n)[regret.argmin(axis=1)]
    if reliability == .5:
        # Select the signal-independent optimum in this degenerate case.
        costs = regret
        equalities = np.ones((1, n))
    else:
        costs = (channel(reliability)[:, :, None] * regret[:, None, :]).reshape(2, -1)
        equalities = np.kron(np.eye(2), np.ones(n))
    k = costs.shape[1]
    solved = linprog(np.r_[np.zeros(k), 1.],
                     A_ub=np.column_stack((1000*costs, -np.ones(2))), b_ub=[0, 0],
                     A_eq=np.column_stack((equalities, np.zeros(len(equalities)))),
                     b_eq=np.ones(len(equalities)), bounds=(0, None), method='highs')
    if not solved.success:
        raise RuntimeError(solved.message)
    policy = solved.x[:-1].reshape(-1, n)
    if reliability == .5:
        policy = np.repeat(policy, 2, axis=0)
    np.testing.assert_allclose(policy.sum(axis=1), 1, atol=1e-10)
    value = (channel(reliability) * (regret @ policy.T)).sum(axis=1).max()
    np.testing.assert_allclose(value * 1000, solved.fun, atol=1e-8)
    return policy


def regret_matrix(data):
    # Input arrays end with method, domain, action.
    return data - data.min(axis=-1, keepdims=True)


def worst(regret, policy, rho):
    return scene_risks(regret, policy, rho).max(axis=(-2, -1))


def scene_risks(regret, policy, rho):
    return np.einsum('dh,mha,...mda->...md', channel(rho), policy, regret)


def main():
    rows = read(ROOT / 'endpoints.csv')
    fit, fit_seeds = load_cube(rows, 'fit', 5)
    fresh, fresh_seeds = load_cube(rows, 'new', 6)
    assert not set(np.ravel(fit_seeds)).intersection(np.ravel(fresh_seeds))
    dev = regret_matrix(fit.mean(axis=1).transpose(1, 0, 2))
    new = regret_matrix(fresh.mean(axis=1).transpose(1, 0, 2))
    policies = [np.array([fit_policy(regret, r) for regret in dev]) for r in GRID]
    policy_rows = []
    for r, policy in zip(GRID, policies):
        for m, method in enumerate(METHODS):
            for h, hint in enumerate(DOMAINS):
                for a, action in enumerate(ACTIONS):
                    policy_rows.append(dict(assumed=r, optimizer=method, hint=hint,
                                            action=action, weight=policy[m,h,a]))
    write('rules.csv', policy_rows)

    all_scores, diagonal = [], []
    for i, rho in enumerate(GRID):
        baseline_dev = worst(dev, policies[0], rho)
        baseline_new = worst(new, policies[0], rho)
        for j, assumed in enumerate(GRID):
            fit_risk = worst(dev, policies[j], rho)
            new_risk = worst(new, policies[j], rho)
            row = dict(actual=rho, assumed=assumed, fit_worst=fit_risk, new_worst=new_risk,
                       fit_gain=baseline_dev-fit_risk, new_gain=baseline_new-new_risk)
            all_scores.append(row)
            if i == j:
                diagonal.append(row)
    np.testing.assert_allclose(diagonal[-1]['fit_worst'], 0, atol=1e-12)
    assert np.max(np.diff([r['fit_worst'] for r in diagonal])) < 2e-9
    for i, row in enumerate(diagonal):
        best = min(x['fit_worst'] for x in all_scores if x['actual'] == GRID[i])
        assert row['fit_worst'] <= best + 2e-9
    write('scores.csv', all_scores)

    fixed = policies[list(GRID).index(.8)]
    scene_rows = []
    for rho in GRID:
        for m, risks in enumerate(scene_risks(new, fixed, rho)):
            for d, risk in enumerate(risks):
                scene_rows.append(dict(actual=rho, assumed=.8, optimizer=METHODS[m],
                                       domain=DOMAINS[d], new_regret=risk))
    write('fixed_rule_scenes.csv', scene_rows)

    rng = np.random.default_rng(91731)
    resampled = [fresh[d][rng.integers(0,6,size=(10000,6))].mean(axis=1) for d in range(2)]
    boot = regret_matrix(np.stack(resampled, axis=2))
    summary = []
    for rho in (.5, .8, 1.):
        i = np.where(GRID == rho)[0].item()
        baseline = worst(boot, policies[0], rho)
        for label, index in [('ignore', 0), ('matched', i), ('trust', len(GRID)-1)]:
            gain = baseline - worst(boot, policies[index], rho)
            lo, hi = np.quantile(gain, [.025, .975])
            row = next(r for r in all_scores if r['actual'] == rho and r['assumed'] == GRID[index])
            # Same two branches; independent fair-coin messages destroy domain information.
            coin_gain = worst(boot, policies[index], .5) - worst(boot, policies[index], rho)
            coin_lo, coin_hi = np.quantile(coin_gain, [.025, .975])
            coin_risk = worst(new, policies[index], .5)
            summary.append(dict(strategy=label, actual=rho, fit_worst=row['fit_worst'],
                                new_worst=row['new_worst'], gain_over_ignoring=row['new_gain'],
                                seed_sensitivity_low=lo, seed_sensitivity_high=hi,
                                fair_coin_worst=coin_risk, gain_over_fair_coin=coin_risk-row['new_worst'],
                                coin_sensitivity_low=coin_lo, coin_sensitivity_high=coin_hi))
    write('summary.csv', summary)
    for s in summary:
        print(s)


if __name__ == '__main__':
    main()

