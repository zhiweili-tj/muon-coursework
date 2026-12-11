"""Evaluate zero versus 40 scheduled checks under a frozen policy on held-out seeds.

In the extracted simulation bundle with the archived IDX inputs:
    python source/heldout_check_cost.py --train
This runs 96 paired, sequential 1200-update trainings into reproduced/check_cost.
To recompute reported estimates from the distribution's runs:
    python source/heldout_check_cost.py
Use --output reproduced/check_cost to summarize your own repeats.
"""
import argparse
import csv
import io
import json
from math import isclose, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, stdev
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / 'preparation'
ARCHIVE = 'paper_figures_20261122/fresh'
METHODS = ('adamw', 'muon')
DATASETS = ('mnist', 'fashion')
POLICIES = ('fixed', 'early', 'middle', 'late')


def reference_text(relative):
    path = PREP / relative
    if path.is_file():
        return path.read_text(encoding='utf-8-sig')
    with ZipFile(ROOT / 'simulation.zip') as archive:
        return archive.read('preparation/' + relative).decode('utf-8-sig')


def save(path, rows):
    with NamedTemporaryFile('w', newline='', encoding='utf-8', dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def config():
    frozen = json.loads(reference_text(ARCHIVE + '/frozen_policies.json'))
    weights = {k: v for k, v in frozen['weights']['minimax_mixed'].items() if v}
    assert set(weights) == set(POLICIES[1:]) and isclose(sum(weights.values()), 1.)
    return frozen['seeds'], weights


def training_order(seeds, dataset):
    # Every policy occupies each position in the four-run block three times per data set.
    rng = Random(20261130 + DATASETS.index(dataset))
    groups = [(s, m) for s in seeds for m in METHODS]
    rng.shuffle(groups)
    order = list(POLICIES)
    rng.shuffle(order)
    for i, (seed, method) in enumerate(groups):
        policies = order[i % 4:] + order[:i % 4]
        for pos, policy in enumerate(policies):
            yield i, pos, seed, method, policy


def train(out):
    import torch
    from image_lr_boundary import read_data, original
    sys.path.insert(0, str(PREP / 'phase_budget_20261122/source'))
    import train_phase as phase

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'heldout_check_runs.csv'
    rows = list(csv.DictReader(path.open(encoding='utf-8'))) if path.exists() else []
    done = {(r['dataset'], int(r['seed']), r['method'], r['policy']) for r in rows}
    assert len(done) == len(rows)
    seeds, _ = config()
    recipes = {'mnist': 'supplement_plan_20261115/results/transfer_mnist',
               'fashion': 'next_research_20261114/results'}
    for ds in DATASETS:
        jobs = list(training_order(seeds[ds], ds))
        if all((ds, s, m, p) in done for _, _, s, m, p in jobs):
            continue
        spec = json.loads(reference_text(recipes[ds] + '/frozen_configs.json'))['selected']['steps']
        data = read_data(ds, include_test=False)
        assert 'test' not in data and len(data['validation'][1]) == 6000
        with TemporaryDirectory(dir=out) as scratch:
            # Warm both host/update and Armijo scoring kernels, then discard these models.
            for method in METHODS:
                phase.trial(Path(scratch), original, data, spec[method], ds, 79531, method, 'early', 20)
            for block, position, seed, method, policy in jobs:
                if (ds, seed, method, policy) in done:
                    continue
                row, _, _, _ = phase.trial(Path(scratch), original, data, spec[method],
                                          ds, seed, method, policy, 1200)
                row.update(block=block, position_in_block=position+1)
                rows.append(row)
                save(path, rows)
                print(f"{len(rows)}/96 {ds} {seed} {method} {policy}", flush=True)


def paired_interval(values):
    estimate = mean(values)
    error = stdev(values) / sqrt(len(values))
    radius = t.ppf(.975, len(values)-1) * error
    return estimate, estimate-radius, estimate+radius


def summarize(out):
    with (out/'heldout_check_runs.csv').open(newline='', encoding='utf-8') as f:
        raw = list(csv.DictReader(f))
    seeds, weights = config()
    by_key = {(r['dataset'], int(r['seed']), r['method'], r['policy']):r for r in raw}
    assert len(by_key) == len(raw) == 96
    pairs, summaries = [], []
    for ds in DATASETS:
        archive = list(csv.DictReader(io.StringIO(reference_text(f'{ARCHIVE}/{ds}/runs.csv'))))
        originals = {(int(r['seed']), r['method'], r['policy']):r for r in archive}
        for method in METHODS:
            group = []
            for seed in seeds[ds]:
                r = {p: by_key[ds,seed,method,p] for p in POLICIES}
                assert all(int(v['steps'])==1200 and v['status']=='ok' and
                           v['test_accessed']=='False' for v in r.values())
                assert len({v['initialization'] for v in r.values()}) == 1
                assert len({v['batch_sequence'] for v in r.values()}) == 1
                for p, v in r.items():
                    n = 0 if p == 'fixed' else 40
                    assert (int(v['decision_events']),int(v['extra_forwards']),
                            int(v['extra_hidden_backward_passes'])) == (n,5*n,2*n)
                item = dict(dataset=ds, method=method, seed=seed)
                for metric in ['train_seconds','validation_ce']:
                    item['zero_'+metric] = float(r['fixed'][metric])
                    item['mixed_'+metric] = sum(w*float(r[p][metric]) for p,w in weights.items())
                item['ce_reduction'] = item['zero_validation_ce']-item['mixed_validation_ce']
                item['extra_seconds'] = item['mixed_train_seconds']-item['zero_train_seconds']
                item['extra_time_percent'] = 100*item['extra_seconds']/item['zero_train_seconds']
                item['archived_initial_hash_matches'] = sum(
                    r[p]['initialization']==originals[seed,method,p]['initialization'] for p in weights)
                item['archived_batch_hash_matches'] = sum(
                    r[p]['batch_sequence']==originals[seed,method,p]['batch_sequence'] for p in weights)
                group.append(item)
            pairs.extend(group)
            def avg(k): return mean(v[k] for v in group)
            gain, low, high = paired_interval([v['ce_reduction'] for v in group])
            seconds, time_low, time_high = paired_interval([v['extra_seconds'] for v in group])
            row = dict(dataset=ds, method=method, n=len(group), zero_ce=avg('zero_validation_ce'),
                       mixed_ce=avg('mixed_validation_ce'), ce_reduction=gain,
                       ci95_low=low, ci95_high=high, lower_ce_seeds=sum(v['ce_reduction']>0 for v in group),
                       zero_seconds=avg('zero_train_seconds'), mixed_seconds=avg('mixed_train_seconds'),
                       extra_time_percent=100*seconds/avg('zero_train_seconds'),
                       median_seed_extra_time_percent=median(v['extra_time_percent'] for v in group),
                       extra_seconds=seconds, extra_seconds_ci95_low=time_low, extra_seconds_ci95_high=time_high)
            se = stdev(v['ce_reduction'] for v in group) / sqrt(len(group))
            row['p_ce_unadjusted'] = 2*t.sf(abs(gain)/se,len(group)-1) if se else float(gain==0)
            summaries.append(row)
    # The four pre-specified CE contrasts form one family. Confidence intervals remain per contrast.
    largest = 0.
    for j,row in enumerate(sorted(summaries, key=lambda r: r['p_ce_unadjusted'])):
        largest = max(largest, (len(summaries)-j)*row['p_ce_unadjusted'])
        row['p_ce_holm4'] = min(1., largest)
    save(out/'heldout_check_pairs.csv', pairs)
    save(out/'heldout_check_summary.csv', summaries)
    for row in summaries:
        print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    folder = args.output or (ROOT/'reproduced/check_cost' if args.train else ROOT/'results')
    if args.train:
        train(folder)
    summarize(folder)
