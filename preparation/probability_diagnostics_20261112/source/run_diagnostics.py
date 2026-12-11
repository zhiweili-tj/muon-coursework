"""Frozen Fashion-MNIST replication and trajectory runs; no hyperparameter search.

Reuse the preceding experiment's data, model, optimizer and schedule functions.
Only final raw logits are exported; calibration is a separate offline analysis.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT.parent
PREVIOUS = PREP / 'coursework_completion_20261112'
sys.path.insert(0, str(PREVIOUS / 'source'))
import fashion_experiment as previous

RESULTS = ROOT / 'results'
SEEDS = [1501, 1511, 1523, 1531, 1543]
METHODS = ['adamw', 'muon']
RECIPES = {'short': {'adamw': .01, 'muon': .015}, 'time': {'adamw': .003, 'muon': .005}}
TRAJECTORY_CHECKPOINTS = [0, 150, 300, 600, 1200, 2400, 3600]
BATCH_SIZE = previous.BATCH_SIZE
AUX_LR = previous.AUX_LR
CALL_CAP = 48
TRAIN_SECONDS_CAP = 1200.
EVAL_BATCH_SIZE = 64

write_json = previous.write_json
write_csv = previous.write_csv


def verify_frozen_recipes():
    path = PREVIOUS / 'results/frozen_configs.json'
    config = json.loads(path.read_text(encoding='utf-8'))
    for recipe, budget in [('short', 'steps'), ('time', 'time')]:
        for method in METHODS:
            assert config['selected'][budget][method]['hidden_lr'] == RECIPES[recipe][method]
            assert config['selected'][budget][method]['aux_lr'] == AUX_LR
    return str(path)


def load_data(include_test):
    # Redirect only the reused loader's result destination; its source data path stays immutable.
    old_results = previous.RESULTS
    previous.RESULTS = RESULTS
    try:
        data = previous.load_data(include_test=include_test)
    finally:
        previous.RESULTS = old_results
    with np.load(RESULTS / 'split_indices.npz') as new, np.load(PREVIOUS / 'results/split_indices.npz') as old:
        assert np.array_equal(new['train'], old['train'])
        assert np.array_equal(new['validation'], old['validation'])
    metadata_path = RESULTS / 'data_split.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    metadata.update(test_policy='Test IDX read only for formal replication/trajectory; final-model predictions only',
                    previous_split_verified_equal=True, source_dataset_directory=str(previous.DATA.resolve()))
    write_json(metadata_path, metadata)
    return data


def one_update(model, optimizers, data, generator, lr_factor):
    """Same ordered numerical training operations as previous.run_trial."""
    model.train()
    indices = torch.randint(len(data['train'][1]), (BATCH_SIZE,), generator=generator)
    x, y = data['train'][0][indices], data['train'][1][indices]
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.)
    for opt in optimizers:
        for group in opt.param_groups:
            group['lr'] = group['initial_lr'] * lr_factor
    tick = time.perf_counter()
    for opt in optimizers:
        opt.step()
    return indices, time.perf_counter() - tick


@torch.no_grad()
def predict(model, pair):
    model.eval()
    x, y = pair
    chunks = []
    for start in range(0, len(y), EVAL_BATCH_SIZE):
        logits = model(x[start:start + EVAL_BATCH_SIZE])
        if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite or non-FP32 exported logits')
        chunks.append(logits.numpy().copy())
    raw_logits = np.concatenate(chunks)
    labels = y.numpy().copy()
    # Scores are derived from the exact FP32 values saved to NPZ; reduction uses FP64.
    ce = F.cross_entropy(torch.from_numpy(raw_logits).double(), y).item()
    accuracy = float((raw_logits.argmax(1) == labels).mean())
    return raw_logits, labels, {'ce': ce, 'accuracy': accuracy}


def make_job(experiment, method, seed, recipe, budget='steps'):
    if experiment == 'trajectory':
        budget_value = 3600
    elif experiment == 'smoke':
        budget_value = 20 if budget == 'steps' else .2
    else:
        budget_value = 600 if budget == 'steps' else 10.
    return dict(experiment=experiment, method=method, seed=seed, recipe=recipe, budget=budget,
                budget_value=budget_value, hidden_lr=RECIPES[recipe][method], aux_lr=AUX_LR,
                run_id=f'{experiment}_{budget}_{recipe}_{method}_s{seed}')


def run_trial(job, data, training_seconds_available=TRAIN_SECONDS_CAP):
    torch.manual_seed(job['seed'])
    model = previous.FashionMLP()
    opts, groups = previous.build_optimizers(model, job['method'], job['hidden_lr'])
    init_id = previous.initial_fingerprint(model)
    generator = torch.Generator().manual_seed(job['seed'] + 100000)
    batch_digest = hashlib.sha256()
    batch_prefixes = []
    first_indices = None
    train_seconds = optimizer_seconds = 0.
    steps = 0
    last_step_seconds = 0.
    first_lr_factor = last_lr_factor = None
    curves = []
    budget_value = job['budget_value']
    is_trajectory = job['experiment'] == 'trajectory'
    checkpoints = TRAJECTORY_CHECKPOINTS if is_trajectory else [0, .25, .5, .75, 1.]
    next_checkpoint = 1
    row = dict(job, batch_size=BATCH_SIZE, clip_gradient_norm=1., dtype='float32', weight_decay=0.,
               parameter_count=sum(p.numel() for p in model.parameters()), groups=groups,
               initial_parameter_sha256=init_id, batch_rng_seed=job['seed'] + 100000,
               evaluation_batch_size=EVAL_BATCH_SIZE,
               schedule_total_steps=3600 if is_trajectory else (int(budget_value) if job['budget'] == 'steps' else None))
    whole_start = time.perf_counter()

    def point(checkpoint):
        logits, labels, metrics = predict(model, data['validation'])
        curves.append(dict(run_id=job['run_id'], experiment=job['experiment'], budget=job['budget'],
            recipe=job['recipe'], method=job['method'], seed=job['seed'], hidden_lr=job['hidden_lr'],
            checkpoint_fraction=checkpoint / 3600 if is_trajectory else checkpoint,
            step=steps, units=steps * BATCH_SIZE, train_seconds=train_seconds,
            val_ce=metrics['ce'], val_accuracy=metrics['accuracy']))
        return logits, labels, metrics

    last_logits, last_labels, last = point(0)
    status = 'ok'
    error = None
    in_training_step = False
    tick = 0.
    try:
        while (steps < budget_value if job['budget'] == 'steps' else train_seconds < budget_value):
            # Stop a budget-exhausted run rather than silently extending the declared allowance.
            if train_seconds + max(2 * last_step_seconds, .05) >= training_seconds_available:
                raise RuntimeError('Cumulative training-time budget exhausted before next complete step')
            tick = time.perf_counter()
            in_training_step = True
            progress = steps / (budget_value - 1) if job['budget'] == 'steps' else train_seconds / budget_value
            lr_factor = previous.schedule(progress)
            indices, optimizer_duration = one_update(model, opts, data, generator, lr_factor)
            last_step_seconds = time.perf_counter() - tick
            in_training_step = False
            train_seconds += last_step_seconds
            optimizer_seconds += optimizer_duration
            steps += 1
            # Provenance diagnostics are outside the training clock.
            batch_digest.update(indices.numpy().tobytes())
            batch_prefixes.append(batch_digest.hexdigest())
            if first_indices is None:
                first_indices = indices[:64].tolist()
                first_lr_factor = lr_factor
            last_lr_factor = lr_factor
            completed = steps if is_trajectory else (steps / budget_value if job['budget'] == 'steps' else train_seconds / budget_value)
            while next_checkpoint < len(checkpoints) and completed >= checkpoints[next_checkpoint]:
                last_logits, last_labels, last = point(checkpoints[next_checkpoint])
                next_checkpoint += 1
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite final parameters')
        artifacts = RESULTS / 'artifacts' / job['attempt_id']
        artifacts.mkdir(parents=True, exist_ok=True)
        payload = {'validation_logits': last_logits.astype(np.float32, copy=False),
                   'validation_labels': last_labels.astype(np.int64, copy=False)}
        if job['experiment'] != 'smoke':
            test_logits, test_labels, test_metrics = predict(model, data['test'])
            payload.update(test_logits=test_logits.astype(np.float32, copy=False),
                           test_labels=test_labels.astype(np.int64, copy=False))
            row.update({'test_' + key: value for key, value in test_metrics.items()})
        logit_path = artifacts / 'predictions.npz'
        checkpoint_path = artifacts / 'final_state.pt'
        np.savez_compressed(logit_path, **payload)
        torch.save({'model_state_dict': {name: p.detach().cpu().clone() for name, p in model.state_dict().items()},
                    'configuration': {k: v for k, v in job.items()}, 'steps': steps}, checkpoint_path)
        row.update(logit_path=str(logit_path.resolve()), checkpoint_path=str(checkpoint_path.resolve()))
    except Exception:
        if in_training_step:
            train_seconds += time.perf_counter() - tick
        status = 'failed'
        error = traceback.format_exc()
    row.update(status=status, error=error, steps=steps, units=steps * BATCH_SIZE,
        train_seconds=train_seconds, optimizer_seconds=optimizer_seconds,
        last_step_seconds=last_step_seconds,
        time_budget_overshoot=max(0., train_seconds - budget_value) if job['budget'] == 'time' else 0.,
        elapsed_including_evaluation_exports_and_diagnostics=time.perf_counter() - whole_start,
        state_tensor_bytes=previous.base.state_bytes(opts), val_ce=last['ce'], val_accuracy=last['accuracy'],
        first_lr_factor=first_lr_factor, last_lr_factor=last_lr_factor,
        batch_prefix_sha256=batch_prefixes, first_batch_first64_indices=first_indices)
    return row, curves


def records():
    return [json.loads(path.read_text(encoding='utf-8')) for path in sorted((RESULTS / 'runs').glob('*.json'))]


def successes():
    return [r for r in records() if r['status'] == 'ok']


def save_aggregates():
    rows = records()
    flat = []
    curves = []
    for row in rows:
        item = {k: v for k, v in row.items() if k not in ('groups', 'batch_prefix_sha256', 'first_batch_first64_indices')}
        item['group_config_json'] = json.dumps(row.get('groups'), ensure_ascii=False)
        flat.append(item)
        path = RESULTS / 'curves' / (row['attempt_id'] + '.csv')
        if path.exists():
            with path.open(encoding='utf-8', newline='') as f:
                curves.extend(csv.DictReader(f))
    write_csv(RESULTS / 'runs.csv', flat)
    write_csv(RESULTS / 'curves.csv', curves)
    write_json(RESULTS / 'budget.json', {
        'training_calls': len(rows), 'successful_formal': sum(r['status'] == 'ok' and r['experiment'] != 'smoke' for r in rows),
        'smoke_calls': sum(r['experiment'] == 'smoke' for r in rows),
        'failed_calls': sum(r['status'] != 'ok' for r in rows),
        'training_seconds': sum(r.get('train_seconds', 0.) for r in rows),
        'call_cap': CALL_CAP, 'training_seconds_cap': TRAIN_SECONDS_CAP,
        'budget_scope': 'New round only; prior rounds are neither rerun nor charged to this allowance',
    })


def verify_pairs(rows):
    checks = []
    # Compare even across experiments: same seed must have the same complete random-batch prefix.
    for seed in sorted({r['seed'] for r in rows}):
        matched = [r for r in rows if r['seed'] == seed]
        reference = max(matched, key=lambda r: r['steps'])
        for other in matched:
            if other['run_id'] == reference['run_id']:
                continue
            common = min(reference['steps'], other['steps'])
            assert reference['initial_parameter_sha256'] == other['initial_parameter_sha256']
            assert reference['batch_prefix_sha256'][:common] == other['batch_prefix_sha256'][:common]
            assert reference['first_batch_first64_indices'] == other['first_batch_first64_indices']
            checks.append(dict(seed=seed, reference=reference['run_id'], comparison=other['run_id'],
                common_steps=common, initial_parameters_equal=True, complete_common_batch_prefix_equal=True))
    return checks


def execute(jobs, data, retry_failed=False):
    for original_job in jobs:
        job = dict(original_job)
        old = records()
        matching = [r for r in old if r['run_id'] == job['run_id']]
        if any(r['status'] == 'ok' for r in matching):
            print('SKIP completed', job['run_id'], flush=True)
            continue
        if matching and not retry_failed:
            raise RuntimeError('Retained failed/incomplete attempt; inspect before --retry-failed: ' + job['run_id'])
        spent = sum(r.get('train_seconds', 0.) for r in old)
        rates = [r['train_seconds'] / r['steps'] for r in old
                 if r['status'] == 'ok' and r['method'] == job['method'] and r['steps'] > 0]
        estimate = (5. if job['experiment'] == 'smoke' else
                    job['budget_value'] + 2. if job['budget'] == 'time' else
                    job['budget_value'] * max(rates, default=.02) * 1.25)
        if len(old) >= CALL_CAP or spent + estimate > TRAIN_SECONDS_CAP:
            raise RuntimeError(f'Budget limit: calls={len(old)}, train_seconds={spent:.3f}, next_estimate={estimate:.3f}')
        job['attempt_id'] = job['run_id'] + '_attempt' + str(len(matching) + 1)
        path = RESULTS / 'runs' / (job['attempt_id'] + '.json')
        write_json(path, dict(job, status='started', train_seconds=0.))
        print('START', job['attempt_id'], flush=True)
        try:
            row, curves = run_trial(job, data, TRAIN_SECONDS_CAP - spent)
        except Exception:
            row = dict(job, status='failed', train_seconds=0., steps=0, error=traceback.format_exc())
            curves = []
        write_json(path, row)
        write_csv(RESULTS / 'curves' / (job['attempt_id'] + '.csv'), curves)
        save_aggregates()
        print(json.dumps({k: row.get(k) for k in ('run_id', 'status', 'steps', 'train_seconds', 'val_ce', 'test_ce')}), flush=True)
        if row['status'] != 'ok':
            raise RuntimeError(row['error'])


def summarize():
    save_aggregates()
    rows = successes()
    checks = verify_pairs(rows)
    write_csv(RESULTS / 'pairing_checks.csv', checks)
    summaries = []
    effects = []
    pairs = []
    for experiment, budget, recipe in [('replication', 'steps', 'short'), ('replication', 'time', 'time'),
                                       ('trajectory', 'steps', 'short'), ('trajectory', 'steps', 'time')]:
        selected = [r for r in rows if (r['experiment'], r['budget'], r['recipe']) == (experiment, budget, recipe)]
        if len(selected) != 10:
            continue
        for method in METHODS:
            group = [r for r in selected if r['method'] == method]
            assert sorted(r['seed'] for r in group) == SEEDS
            entry = dict(experiment=experiment, budget=budget, recipe=recipe, method=method, n=5,
                         hidden_lr=group[0]['hidden_lr'], aux_lr=AUX_LR)
            for metric in ('test_ce', 'test_accuracy', 'val_ce', 'val_accuracy', 'steps', 'train_seconds', 'optimizer_seconds', 'state_tensor_bytes'):
                entry[metric + '_mean'] = float(np.mean([r[metric] for r in group]))
                entry[metric + '_sd'] = float(np.std([r[metric] for r in group], ddof=1))
            summaries.append(entry)
        current_pairs = []
        for seed in SEEDS:
            a = next(r for r in selected if r['method'] == 'adamw' and r['seed'] == seed)
            m = next(r for r in selected if r['method'] == 'muon' and r['seed'] == seed)
            pair = dict(experiment=experiment, budget=budget, recipe=recipe, seed=seed,
                adamw_test_ce=a['test_ce'], muon_test_ce=m['test_ce'], test_ce_difference=m['test_ce'] - a['test_ce'],
                test_accuracy_difference_pp=100 * (m['test_accuracy'] - a['test_accuracy']),
                train_seconds_difference_pct=100 * (m['train_seconds'] / a['train_seconds'] - 1),
                optimizer_seconds_difference_pct=100 * (m['optimizer_seconds'] / a['optimizer_seconds'] - 1),
                steps_difference=m['steps'] - a['steps'])
            current_pairs.append(pair)
            pairs.append(pair)
        for metric in ('test_ce_difference', 'test_accuracy_difference_pp', 'train_seconds_difference_pct',
                       'optimizer_seconds_difference_pct', 'steps_difference'):
            result = dict(experiment=experiment, budget=budget, recipe=recipe, metric=metric,
                          comparison='muon_minus_adamw', **previous.paired_summary([r[metric] for r in current_pairs]))
            if metric == 'test_ce_difference':
                result['improved_seeds'] = sum(r[metric] < 0 for r in current_pairs)
            effects.append(result)
    # Two replication contrasts are one family; the two pre-fixed trajectory recipe contrasts another.
    for experiment in ('replication', 'trajectory'):
        primary = [r for r in effects if r['experiment'] == experiment and r['metric'] == 'test_ce_difference']
        if len(primary) == 2:
            for row, p in zip(primary, previous.holm_adjust([r['p_two_sided'] for r in primary])):
                row['p_holm_two_recipes'] = p
    write_csv(RESULTS / 'summary.csv', summaries)
    write_csv(RESULTS / 'paired_differences.csv', pairs)
    write_csv(RESULTS / 'effects.csv', effects)
    print(json.dumps({'successful_formal': sum(r['experiment'] != 'smoke' for r in rows),
                      'pairing_checks': len(checks), 'complete_summary_groups': len(summaries)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['smoke', 'replication', 'trajectory', 'summarize'])
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    source_config = verify_frozen_recipes()
    write_json(RESULTS / 'environment.json', {
        'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
        'platform': platform.platform(), 'cpu': platform.processor(), 'intraop_threads': 2, 'interop_threads': 1,
        'dtype': 'float32', 'device': 'CPU', 'deterministic_algorithms': True, 'evaluation_batch_size': EVAL_BATCH_SIZE,
        'model_data_optimizer_module': str(Path(previous.__file__).resolve()), 'frozen_recipe_source': source_config,
        'new_seeds': SEEDS, 'recipes': RECIPES, 'trajectory_checkpoints': TRAJECTORY_CHECKPOINTS,
        'test_policy': 'Final-model export only for formal runs; no test files in smoke; no configuration selection',
    })
    if args.phase == 'summarize':
        summarize()
        return
    if args.phase == 'smoke':
        jobs = [make_job('smoke', method, 1493, 'short' if budget == 'steps' else 'time', budget)
                for method in METHODS for budget in ('steps', 'time')]
    else:
        smoke = [r for r in successes() if r['experiment'] == 'smoke']
        assert len(smoke) == 4, 'Four successful smoke calls required before formal training'
        verify_pairs(smoke)
        if args.phase == 'replication':
            jobs = [make_job('replication', method, seed, 'short' if budget == 'steps' else 'time', budget)
                    for method in METHODS for seed in SEEDS for budget in ('steps', 'time')]
        else:
            jobs = [make_job('trajectory', method, seed, recipe) for method in METHODS for seed in SEEDS for recipe in RECIPES]
    random.Random({'smoke': 202611123, 'replication': 202611124, 'trajectory': 202611125}[args.phase]).shuffle(jobs)
    data = load_data(include_test=args.phase != 'smoke')
    execute(jobs, data, args.retry_failed)
    summarize()


if __name__ == '__main__':
    main()
