"""Frozen Fashion-MNIST experiment; see ../IMPLEMENTATION_PLAN.md.

Run phases separately: smoke, development, confirm, summarize. No downloads.
The existing project Muon kernel is imported unchanged.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import random
import struct
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT.parent
sys.path.insert(0, str(PREP / 'final_supplement/experiments/source'))
import base_experiment as base

DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
DEV_SEEDS = [1201, 1213]
CONFIRM_SEEDS = [1301, 1303, 1307, 1319, 1321]
GRIDS = {'adamw': [.001, .003, .01], 'muon': [.005, .015, .045]}
BUDGETS = {'steps': 600, 'time': 10.0}
METHODS = list(GRIDS)
AUX_LR = .003
BATCH_SIZE = 128
SPLIT_SEED = 20261112
CALL_CAP = 52
TRAIN_SECONDS_CAP = 1200.0


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_idx(path):
    with gzip.open(path, 'rb') as f:
        raw = f.read()
    zero, dtype, ndim = struct.unpack('>HBB', raw[:4])
    if zero != 0 or dtype != 8 or ndim not in (1, 3):
        raise ValueError(f'Unexpected IDX format: {path}')
    shape = struct.unpack('>' + 'I' * ndim, raw[4:4 + 4 * ndim])
    values = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    if values.size != math.prod(shape):
        raise ValueError(f'IDX payload length mismatch: {path}')
    return values.reshape(shape).copy()


def load_data(include_test=False):
    labels = read_idx(DATA / 'train-labels-idx1-ubyte.gz')
    images = read_idx(DATA / 'train-images-idx3-ubyte.gz')
    assert images.shape == (60000, 28, 28) and labels.shape == (60000,)
    indices = np.arange(len(labels))
    train, val = train_test_split(indices, test_size=6000, stratify=labels,
                                 random_state=SPLIT_SEED)
    split_path = RESULTS / 'split_indices.npz'
    if split_path.exists():
        with np.load(split_path) as stored:
            assert np.array_equal(train, stored['train'])
            assert np.array_equal(val, stored['validation'])
    else:
        RESULTS.mkdir(parents=True, exist_ok=True)
        np.savez(split_path, train=train, validation=val)
    x = torch.from_numpy(images.reshape(-1, 784)).float().div_(255)
    y = torch.from_numpy(labels.astype(np.int64))
    data = {'train': (x[train], y[train]), 'validation': (x[val], y[val])}
    if include_test:
        xt = read_idx(DATA / 't10k-images-idx3-ubyte.gz')
        yt = read_idx(DATA / 't10k-labels-idx1-ubyte.gz')
        assert xt.shape == (10000, 28, 28) and yt.shape == (10000,)
        data['test'] = (torch.from_numpy(xt.reshape(-1, 784)).float().div_(255),
                        torch.from_numpy(yt.astype(np.int64)))
    write_json(RESULTS / 'data_split.json', {
        'split_seed': SPLIT_SEED, 'training_count': len(train), 'validation_count': len(val),
        'official_test_count': 10000, 'split_disjoint': len(set(train) & set(val)) == 0,
        'train_class_counts': np.bincount(labels[train], minlength=10).tolist(),
        'validation_class_counts': np.bincount(labels[val], minlength=10).tolist(),
        'normalization': 'fixed pixel range / 255', 'augmentation': None,
        'test_policy': 'IDX files read and final model evaluated only in confirm phase',
    })
    return data


class FashionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 32)
        self.head = nn.Linear(32, 10)

    def forward(self, x):
        return self.head(F.relu(self.fc2(F.relu(self.fc1(x)))))


def hidden_parameter(name):
    return name in ('fc1.weight', 'fc2.weight')


def build_optimizers(model, method, hidden_lr):
    named = dict(model.named_parameters())
    hidden = [p for n, p in named.items() if hidden_parameter(n)]
    aux_matrix = [p for n, p in named.items() if not hidden_parameter(n) and p.ndim >= 2]
    vector = [p for p in named.values() if p.ndim < 2]
    groups = [dict(params=aux_matrix, lr=AUX_LR, label='aux_matrix', weight_decay=0.),
              dict(params=vector, lr=AUX_LR, label='vector', weight_decay=0.)]
    if method == 'adamw':
        groups.insert(0, dict(params=hidden, lr=hidden_lr, label='hidden_matrix', weight_decay=0.))
    elif method != 'muon':
        raise ValueError(method)
    opts = [torch.optim.AdamW(groups, betas=(.9, .95), eps=1e-8, foreach=False)]
    if method == 'muon':
        muon = base.Muon(hidden, hidden_lr, 'rms', 0.)
        muon.param_groups[0]['label'] = 'hidden_matrix'
        opts.append(muon)
    description = []
    parameter_names = {id(p): n for n, p in named.items()}
    for opt in opts:
        for group in opt.param_groups:
            group['initial_lr'] = group['lr']
            description.append({
                'optimizer': type(opt).__name__, 'label': group['label'],
                'initial_lr': group['lr'], 'weight_decay': group['weight_decay'],
                'names': [parameter_names[id(p)] for p in group['params']],
                'shapes': [list(p.shape) for p in group['params']],
                'parameters': sum(p.numel() for p in group['params']),
            })
    all_params = [p for opt in opts for g in opt.param_groups for p in g['params']]
    assert len({id(p) for p in all_params}) == len(all_params) == len(named)
    return opts, description


def schedule(progress):
    p = min(1., max(0., progress))
    return p / .1 if p <= .1 else .1 + .45 * (1 + math.cos(math.pi * (p - .1) / .9))


def initial_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def evaluate(model, pair):
    model.eval()
    total_loss = 0.
    correct = 0
    x, y = pair
    for start in range(0, len(y), 1024):
        target = y[start:start + 1024]
        logits = model(x[start:start + 1024])
        total_loss += F.cross_entropy(logits, target, reduction='sum').item()
        correct += int((logits.argmax(-1) == target).sum())
    return {'ce': total_loss / len(y), 'accuracy': correct / len(y)}


def make_job(stage, budget, method, seed, hidden_lr):
    return dict(stage=stage, budget=budget, method=method, seed=seed, hidden_lr=hidden_lr,
                run_id=f'{stage}_{budget}_{method}_s{seed}_h{hidden_lr:g}')


def run_trial(job, data):
    torch.manual_seed(job['seed'])
    model = FashionMLP()
    opts, groups = build_optimizers(model, job['method'], job['hidden_lr'])
    init_id = initial_fingerprint(model)
    generator = torch.Generator().manual_seed(job['seed'] + 100000)
    is_smoke = job['stage'] == 'smoke'
    budget_value = (20 if job['budget'] == 'steps' else .2) if is_smoke else BUDGETS[job['budget']]
    train_seconds = optimizer_seconds = 0.
    steps = 0
    last_step_seconds = 0.
    curves = []
    batch_digest = hashlib.sha256()
    batch_prefixes = []
    first_indices = None
    first_lr_factor = last_lr_factor = None
    row = dict(job, aux_lr=AUX_LR, batch_size=BATCH_SIZE, budget_value=budget_value,
               parameter_count=sum(p.numel() for p in model.parameters()), groups=groups,
               initial_parameter_sha256=init_id, batch_rng_seed=job['seed'] + 100000,
               dtype='float32', clip_gradient_norm=1., weight_decay=0.)
    whole_start = time.perf_counter()

    def point(fraction):
        metrics = evaluate(model, data['validation'])
        curves.append(dict(run_id=job['run_id'], stage=job['stage'], budget=job['budget'],
                           method=job['method'], seed=job['seed'], hidden_lr=job['hidden_lr'],
                           checkpoint_fraction=fraction, step=steps, units=steps * BATCH_SIZE,
                           train_seconds=train_seconds, val_ce=metrics['ce'],
                           val_accuracy=metrics['accuracy']))
        return metrics

    last = point(0.)
    next_checkpoint = 1
    status = 'ok'
    failure = None
    try:
        while (steps < budget_value if job['budget'] == 'steps' else train_seconds < budget_value):
            # Everything between these clocks is training work; diagnostics below are excluded.
            tick = time.perf_counter()
            progress = steps / (budget_value - 1) if job['budget'] == 'steps' else train_seconds / budget_value
            lr_factor = schedule(progress)
            model.train()
            indices = torch.randint(len(data['train'][1]), (BATCH_SIZE,), generator=generator)
            x, y = data['train'][0][indices], data['train'][1][indices]
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            for opt in opts:
                for group in opt.param_groups:
                    group['lr'] = group['initial_lr'] * lr_factor
            opt_tick = time.perf_counter()
            for opt in opts:
                opt.step()
            optimizer_seconds += time.perf_counter() - opt_tick
            last_step_seconds = time.perf_counter() - tick
            train_seconds += last_step_seconds
            steps += 1
            # These hashes have one consumer: verification of the full common batch prefix.
            batch_digest.update(indices.numpy().tobytes())
            batch_prefixes.append(batch_digest.hexdigest())
            if first_indices is None:
                first_indices = indices[:64].tolist()
                first_lr_factor = lr_factor
            last_lr_factor = lr_factor
            completion = steps / budget_value if job['budget'] == 'steps' else train_seconds / budget_value
            if next_checkpoint <= 4 and completion >= next_checkpoint / 4:
                while next_checkpoint <= 4 and completion >= next_checkpoint / 4:
                    last = point(next_checkpoint / 4)
                    next_checkpoint += 1
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite final parameters')
        if not math.isfinite(last['ce']):
            raise FloatingPointError('Nonfinite validation loss')
        if job['stage'] == 'confirm':
            row.update({'test_' + key: value for key, value in evaluate(model, data['test']).items()})
    except Exception:
        status = 'failed'
        failure = traceback.format_exc()
    row.update(status=status, error=failure, steps=steps, units=steps * BATCH_SIZE,
               train_seconds=train_seconds, optimizer_seconds=optimizer_seconds,
               last_step_seconds=last_step_seconds,
               time_budget_overshoot=max(0., train_seconds - budget_value) if job['budget'] == 'time' else 0.,
               elapsed_including_evaluation_and_diagnostics=time.perf_counter() - whole_start,
               state_tensor_bytes=base.state_bytes(opts),
               val_ce=last['ce'] if math.isfinite(last['ce']) else None,
               val_accuracy=last['accuracy'], first_lr_factor=first_lr_factor,
               last_lr_factor=last_lr_factor, batch_prefix_sha256=batch_prefixes,
               first_batch_first64_indices=first_indices)
    return row, curves


def records():
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted((RESULTS / 'runs').glob('*.json'))]


def successes():
    return [row for row in records() if row['status'] == 'ok']


def save_aggregates():
    rows = records()
    flat = []
    curves = []
    for row in rows:
        item = {k: v for k, v in row.items() if k not in ('batch_prefix_sha256', 'first_batch_first64_indices', 'groups')}
        item['group_config_json'] = json.dumps(row.get('groups'), ensure_ascii=False)
        flat.append(item)
        path = RESULTS / 'curves' / (row['attempt_id'] + '.csv')
        if path.exists():
            with path.open(encoding='utf-8', newline='') as f:
                curves.extend(csv.DictReader(f))
    write_csv(RESULTS / 'runs.csv', flat)
    write_csv(RESULTS / 'learning_curves.csv', curves)
    write_json(RESULTS / 'budget.json', {
        'training_calls': len(rows), 'successful_formal': sum(r['status'] == 'ok' and r['stage'] != 'smoke' for r in rows),
        'smoke_calls': sum(r['stage'] == 'smoke' for r in rows),
        'failed_calls': sum(r['status'] != 'ok' for r in rows),
        'training_seconds': sum(r.get('train_seconds', 0.) for r in rows),
        'call_cap': CALL_CAP, 'training_seconds_cap': TRAIN_SECONDS_CAP,
    })


def execute_jobs(jobs, data, retry_failed=False):
    for job in jobs:
        old = records()
        previous = [r for r in old if r['run_id'] == job['run_id']]
        if any(r['status'] == 'ok' for r in previous):
            print('SKIP completed', job['run_id'], flush=True)
            continue
        if previous and not retry_failed:
            raise RuntimeError('Failed/incomplete attempt retained; inspect before --retry-failed: ' + job['run_id'])
        spent = sum(r.get('train_seconds', 0.) for r in old)
        if job['stage'] == 'smoke':
            estimate = 5.
        elif job['budget'] == 'time':
            estimate = BUDGETS['time'] + 2.
        else:
            samples = [r['train_seconds'] / r['steps'] for r in old
                       if r['status'] == 'ok' and r['method'] == job['method'] and r['steps'] > 0]
            estimate = 1.25 * BUDGETS['steps'] * max(samples, default=.02)
        if len(old) >= CALL_CAP or spent + estimate > TRAIN_SECONDS_CAP:
            raise RuntimeError(f'Budget exhausted: calls={len(old)}, seconds={spent}, next estimate={estimate}')
        attempt_id = job['run_id'] + '_attempt' + str(len(previous) + 1)
        attempt_path = RESULTS / 'runs' / (attempt_id + '.json')
        write_json(attempt_path, dict(job, attempt_id=attempt_id, status='started', train_seconds=0.))
        print('START', attempt_id, flush=True)
        try:
            row, history = run_trial(job, data)
        except Exception:
            row = dict(job, status='failed', train_seconds=0., steps=0, error=traceback.format_exc())
            history = []
        row['attempt_id'] = attempt_id
        write_json(attempt_path, row)
        write_csv(RESULTS / 'curves' / (attempt_id + '.csv'), history)
        save_aggregates()
        print(json.dumps({k: row.get(k) for k in ('run_id', 'status', 'steps', 'train_seconds', 'val_ce', 'test_ce')}), flush=True)
        if row['status'] != 'ok':
            raise RuntimeError(row['error'])


def freeze_selection():
    rows = [r for r in successes() if r['stage'] == 'development']
    table = []
    selected = {}
    for budget in BUDGETS:
        selected[budget] = {}
        for method in METHODS:
            candidates = []
            for lr in GRIDS[method]:
                subset = [r for r in rows if r['budget'] == budget and r['method'] == method and r['hidden_lr'] == lr]
                assert sorted(r['seed'] for r in subset) == DEV_SEEDS, (budget, method, lr)
                record = dict(budget=budget, method=method, hidden_lr=lr, aux_lr=AUX_LR, n=len(subset),
                              val_ce_mean=float(np.mean([r['val_ce'] for r in subset])),
                              val_ce_sd=float(np.std([r['val_ce'] for r in subset], ddof=1)))
                candidates.append(record)
                table.append(record)
            best = min(candidates, key=lambda r: r['val_ce_mean'])
            selected[budget][method] = {'hidden_lr': best['hidden_lr'], 'aux_lr': AUX_LR,
                'development_mean_val_ce': best['val_ce_mean'],
                'grid_boundary': best['hidden_lr'] in (GRIDS[method][0], GRIDS[method][-1])}
    config = {'selected': selected, 'selection': 'minimum final validation CE averaged over two development seeds',
              'development_seeds': DEV_SEEDS, 'confirmation_seeds': CONFIRM_SEEDS, 'grids': GRIDS,
              'budgets': BUDGETS, 'aux_lr': AUX_LR, 'test_used_for_selection': False}
    frozen = RESULTS / 'frozen_configs.json'
    if frozen.exists():
        assert json.loads(frozen.read_text(encoding='utf-8')) == config, 'Frozen configs changed'
    else:
        write_json(frozen, config)
    write_csv(RESULTS / 'validation_selection.csv', table)
    print('FROZEN', json.dumps(selected), flush=True)
    return config


def paired_summary(values):
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = float(stats.t.ppf(.975, n - 1)) * sd / math.sqrt(n)
    p = float(stats.ttest_1samp(x, 0.).pvalue) if sd > 0 else (1. if mean == 0 else 0.)
    return dict(n=n, mean=mean, sd=sd, ci95_low=mean - half, ci95_high=mean + half, p_two_sided=p)


def holm_adjust(p_values):
    order = np.argsort(p_values)
    adjusted = [0.] * len(p_values)
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, min(1., (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def verify_pairs(rows):
    # Same-seed pairs include multiple rates in development; compare every pair within each budget.
    checks = []
    for stage in sorted({r['stage'] for r in rows}):
        for budget in BUDGETS:
            for seed in sorted({r['seed'] for r in rows if r['stage'] == stage and r['budget'] == budget}):
                matched = [r for r in rows if r['stage'] == stage and r['budget'] == budget and r['seed'] == seed]
                reference = matched[0]
                for other in matched[1:]:
                    common = min(reference['steps'], other['steps'])
                    assert reference['initial_parameter_sha256'] == other['initial_parameter_sha256']
                    assert reference['batch_prefix_sha256'][:common] == other['batch_prefix_sha256'][:common]
                    assert reference['first_batch_first64_indices'] == other['first_batch_first64_indices']
                    checks.append(dict(stage=stage, budget=budget, seed=seed,
                        reference=reference['run_id'], comparison=other['run_id'], common_steps=common,
                        initial_parameters_equal=True, complete_common_batch_prefix_equal=True))
    return checks


def summarize():
    save_aggregates()
    all_rows = successes()
    checks = verify_pairs(all_rows)
    write_csv(RESULTS / 'pairing_checks.csv', checks)
    rows = [r for r in all_rows if r['stage'] == 'confirm']
    if len(rows) != 20:
        print('PARTIAL summary: completed confirmation', len(rows), 'of 20', flush=True)
        return
    summaries = []
    differences = []
    effects = []
    for budget in BUDGETS:
        for method in METHODS:
            selected = [r for r in rows if r['budget'] == budget and r['method'] == method]
            assert sorted(r['seed'] for r in selected) == CONFIRM_SEEDS
            entry = dict(budget=budget, method=method, n=len(selected), hidden_lr=selected[0]['hidden_lr'], aux_lr=AUX_LR)
            for metric in ('test_ce', 'test_accuracy', 'val_ce', 'val_accuracy', 'steps', 'train_seconds', 'optimizer_seconds', 'state_tensor_bytes'):
                values = [r[metric] for r in selected]
                entry[metric + '_mean'] = float(np.mean(values))
                entry[metric + '_sd'] = float(np.std(values, ddof=1))
            summaries.append(entry)
        pairs = []
        for seed in CONFIRM_SEEDS:
            a = next(r for r in rows if r['budget'] == budget and r['method'] == 'adamw' and r['seed'] == seed)
            m = next(r for r in rows if r['budget'] == budget and r['method'] == 'muon' and r['seed'] == seed)
            pair = dict(budget=budget, seed=seed, adamw_test_ce=a['test_ce'], muon_test_ce=m['test_ce'],
                        test_ce_difference=m['test_ce'] - a['test_ce'],
                        test_accuracy_difference_pp=100 * (m['test_accuracy'] - a['test_accuracy']),
                        train_seconds_difference_pct=100 * (m['train_seconds'] / a['train_seconds'] - 1),
                        optimizer_seconds_difference_pct=100 * (m['optimizer_seconds'] / a['optimizer_seconds'] - 1),
                        steps_difference=m['steps'] - a['steps'])
            pairs.append(pair)
            differences.append(pair)
        for metric in ('test_ce_difference', 'test_accuracy_difference_pp', 'train_seconds_difference_pct',
                       'optimizer_seconds_difference_pct', 'steps_difference'):
            effect = dict(budget=budget, metric=metric, comparison='muon_minus_adamw', **paired_summary([p[metric] for p in pairs]))
            if metric == 'test_ce_difference':
                effect['improved_seeds'] = sum(p[metric] < 0 for p in pairs)
                effect['prespecified_support'] = effect['mean'] <= -.01 and effect['ci95_high'] < 0 and effect['improved_seeds'] >= 4
            effects.append(effect)
    primary = [r for r in effects if r['metric'] == 'test_ce_difference']
    for row, p in zip(primary, holm_adjust([r['p_two_sided'] for r in primary])):
        row['p_holm_two_budgets'] = p
    write_csv(RESULTS / 'confirmation_summary.csv', summaries)
    write_csv(RESULTS / 'paired_differences.csv', differences)
    write_csv(RESULTS / 'effects.csv', effects)
    write_json(RESULTS / 'conclusions.json', {
        'primary': primary, 'complete_common_batch_prefix_checks': len(checks), 'pairing_checks_passed': True,
        'interpretation': 'Five training seeds on one fixed dataset split; exploratory paired t intervals; no universal optimizer ranking.',
    })
    print(json.dumps(primary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'development', 'confirm', 'summarize'))
    parser.add_argument('--retry-failed', action='store_true', help='Resume only failed jobs, retaining their prior attempt records.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / 'environment.json', {
        'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
        'platform': platform.platform(), 'cpu': platform.processor(), 'intraop_threads': 2, 'interop_threads': 1,
        'device': 'CPU', 'dtype': 'float32', 'deterministic_algorithms': True,
        'reused_muon_source': str(Path(base.__file__).resolve()),
    })
    if args.phase == 'summarize':
        summarize()
        return
    if args.phase == 'confirm':
        config = freeze_selection()
        jobs = [make_job('confirm', budget, method, seed, config['selected'][budget][method]['hidden_lr'])
                for budget in BUDGETS for method in METHODS for seed in CONFIRM_SEEDS]
    elif args.phase == 'development':
        smoke = [r for r in successes() if r['stage'] == 'smoke']
        assert len(smoke) == 4, 'Four smoke runs must pass before development'
        verify_pairs(smoke)
        jobs = [make_job('development', budget, method, seed, lr)
                for budget in BUDGETS for method in METHODS for seed in DEV_SEEDS for lr in GRIDS[method]]
    else:
        jobs = [make_job('smoke', budget, method, 1193, .003 if method == 'adamw' else .015)
                for budget in BUDGETS for method in METHODS]
    random.Random({'smoke': 202611120, 'development': 202611121, 'confirm': 202611122}[args.phase]).shuffle(jobs)
    data = load_data(include_test=args.phase == 'confirm')
    execute_jobs(jobs, data, args.retry_failed)
    if args.phase == 'development':
        freeze_selection()
    summarize()


if __name__ == '__main__':
    main()
