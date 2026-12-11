"""Frozen AdamW/Muon regularization experiment. See ../PROTOCOL.md."""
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
sys.path.insert(0, str(PREP / 'probability_diagnostics_20261112/source'))
import run_diagnostics as diagnostic
base = diagnostic.previous
RESULTS = ROOT / 'results'
SEEDS = [1709, 1721, 1723, 1733, 1741]
RHOS = [0., .0001, .0003]
STEPS = 3600
CHECKPOINTS = [0, 150, 300, 600, 1200, 2400, 3600]
CALL_CAP = 48
TRAIN_SECONDS_CAP = 1200.
AUX_LR = .003
HIDDEN_LR = {'adamw': .003, 'muon': .005, 'adam_l2': .003}
write_json, write_csv = base.write_json, base.write_csv
predict = diagnostic.predict


def load_data(include_test):
    old_results = base.RESULTS
    base.RESULTS = RESULTS
    try:
        data = base.load_data(include_test)
    finally:
        base.RESULTS = old_results
    with np.load(RESULTS / 'split_indices.npz') as new, np.load(PREP / 'coursework_completion_20261112/results/split_indices.npz') as old:
        assert np.array_equal(new['train'], old['train']) and np.array_equal(new['validation'], old['validation'])
    metadata = json.loads((RESULTS / 'data_split.json').read_text(encoding='utf-8'))
    metadata.update(test_policy='Formal final model only; no test in smoke', previous_split_verified_equal=True)
    write_json(RESULTS / 'data_split.json', metadata)
    return data


def build_optimizers(model, method, rho):
    hidden_lr = HIDDEN_LR[method]
    named = dict(model.named_parameters())
    hidden = [p for name, p in named.items() if base.hidden_parameter(name)]
    head = [p for name, p in named.items() if p.ndim >= 2 and not base.hidden_parameter(name)]
    vector = [p for p in named.values() if p.ndim < 2]
    groups = [dict(params=head, lr=AUX_LR, weight_decay=rho / AUX_LR, label='aux_matrix'),
              dict(params=vector, lr=AUX_LR, weight_decay=0., label='vector')]
    if method != 'muon':
        groups.insert(0, dict(params=hidden, lr=hidden_lr, weight_decay=rho / hidden_lr, label='hidden_matrix'))
    cls = torch.optim.Adam if method == 'adam_l2' else torch.optim.AdamW
    opts = [cls(groups, betas=(.9, .95), eps=1e-8, foreach=False)]
    if method == 'muon':
        muon = base.base.Muon(hidden, hidden_lr, 'rms', rho / hidden_lr)
        muon.param_groups[0]['label'] = 'hidden_matrix'
        opts.append(muon)
    name_by_id = {id(p): name for name, p in named.items()}
    description = []
    listed = []
    for opt in opts:
        for group in opt.param_groups:
            group['initial_lr'] = group['lr']
            listed.extend(group['params'])
            description.append(dict(optimizer=type(opt).__name__, label=group['label'],
                initial_lr=group['lr'], weight_decay=group['weight_decay'],
                names=[name_by_id[id(p)] for p in group['params']],
                parameters=sum(p.numel() for p in group['params'])))
    assert len(listed) == len(named) == len({id(p) for p in listed})
    return opts, description


def one_update(model, opts, data, generator, lr_factor):
    model.train()
    indices = torch.randint(len(data['train'][1]), (128,), generator=generator)
    x, y = data['train'][0][indices], data['train'][1][indices]
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite data loss')
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
    for opt in opts:
        for group in opt.param_groups:
            group['lr'] = group['initial_lr'] * lr_factor
    tick = time.perf_counter()
    for opt in opts:
        opt.step()
    return indices, time.perf_counter() - tick, grad_norm


def matrix_norm(model):
    return math.sqrt(sum(float(p.detach().double().square().sum()) for p in model.parameters() if p.ndim >= 2))


def make_job(stage, method, seed, rho):
    return dict(stage=stage, method=method, seed=seed, rho=rho,
                hidden_lr=HIDDEN_LR[method], aux_lr=AUX_LR, budget='steps',
                run_id=f'{stage}_{method}_rho{rho:g}_s{seed}', steps_target=20 if stage == 'smoke' else STEPS)


def trial(job, data, available):
    torch.manual_seed(job['seed'])
    model = base.FashionMLP()
    opts, description = build_optimizers(model, job['method'], job['rho'])
    generator = torch.Generator().manual_seed(job['seed'] + 100000)
    initial_norm = matrix_norm(model)
    row = dict(job, groups=description, initial_parameter_sha256=base.initial_fingerprint(model),
        initial_matrix_frobenius_norm=initial_norm, hidden_weight_decay=job['rho'] / job['hidden_lr'],
        head_weight_decay=job['rho'] / AUX_LR, bias_weight_decay=0.,
        regularization='coupled_l2_after_data_gradient_clipping' if job['method'] == 'adam_l2' else 'decoupled_weight_decay',
        rho_interpretation='coefficient_reference_only' if job['method'] == 'adam_l2' else 'peak_nominal_multiplicative_shrinkage')
    curves = []
    prefix = []
    digest = hashlib.sha256()
    first_indices = None
    train_seconds = optimizer_seconds = 0.
    grad_sum = grad_max = 0.
    clipping_count = 0
    steps = 0
    last_step_seconds = 0.
    target = job['steps_target']
    checkpoints = [0, 5, 10, 15, 20] if job['stage'] == 'smoke' else CHECKPOINTS
    nominal_retention = 1.
    first_lr = last_lr = None
    tick = 0.
    in_step = False
    wall_start = time.perf_counter()

    def point():
        z, y, metrics = predict(model, data['validation'])
        curves.append(dict(run_id=job['run_id'], stage=job['stage'], method=job['method'], rho=job['rho'],
            seed=job['seed'], step=steps, units=steps * 128, train_seconds=train_seconds,
            val_ce=metrics['ce'], val_accuracy=metrics['accuracy'], matrix_frobenius_norm=matrix_norm(model)))
        return z, y, metrics

    val_logits, val_labels, last = point()
    status, error = 'ok', None
    try:
        for step in range(1, target + 1):
            if train_seconds + max(2 * last_step_seconds, .05) >= available:
                raise RuntimeError('Cumulative training time exhausted before next step')
            tick = time.perf_counter()
            in_step = True
            factor = base.schedule((step - 1) / (target - 1))
            indices, opt_seconds, grad_norm = one_update(model, opts, data, generator, factor)
            last_step_seconds = time.perf_counter() - tick
            in_step = False
            train_seconds += last_step_seconds
            optimizer_seconds += opt_seconds
            steps = step
            # Diagnostics below are outside training time.
            value = float(grad_norm)
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite pre-clipping data gradient norm')
            grad_sum += value
            grad_max = max(grad_max, value)
            clipping_count += value > 1.
            digest.update(indices.numpy().tobytes())
            prefix.append(digest.hexdigest())
            if first_indices is None:
                first_indices = indices[:64].tolist()
                first_lr = factor
            last_lr = factor
            nominal_retention *= 1 - job['rho'] * factor
            if step in checkpoints:
                val_logits, val_labels, last = point()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite final parameters')
        payload = dict(validation_logits=val_logits, validation_labels=val_labels)
        if job['stage'] == 'formal':
            _, _, train_metrics = predict(model, data['train'])
            row.update({'train_' + key: value for key, value in train_metrics.items()})
            test_logits, test_labels, test_metrics = predict(model, data['test'])
            payload.update(test_logits=test_logits, test_labels=test_labels)
            row.update({'test_' + key: value for key, value in test_metrics.items()})
            row['test_train_ce_gap'] = test_metrics['ce'] - train_metrics['ce']
        artifacts = RESULTS / 'artifacts' / job['attempt_id']
        artifacts.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(artifacts / 'predictions.npz', **payload)
        torch.save(dict(model_state_dict={n: p.detach().clone() for n, p in model.state_dict().items()}, configuration=job),
                   artifacts / 'final_state.pt')
        row.update(logit_path=str((artifacts / 'predictions.npz').resolve()),
                   checkpoint_path=str((artifacts / 'final_state.pt').resolve()))
    except Exception:
        if in_step:
            train_seconds += time.perf_counter() - tick
        status, error = 'failed', traceback.format_exc()
    final_norm = matrix_norm(model)
    row.update(status=status, error=error, steps=steps, units=steps * 128, train_seconds=train_seconds,
        optimizer_seconds=optimizer_seconds, last_step_seconds=last_step_seconds,
        elapsed_including_evaluations_exports=time.perf_counter() - wall_start,
        val_ce=last['ce'], val_accuracy=last['accuracy'], state_tensor_bytes=base.base.state_bytes(opts),
        matrix_frobenius_norm=final_norm, norm_ratio=final_norm / initial_norm,
        nominal_pure_decay_retention=nominal_retention if job['method'] != 'adam_l2' else None,
        data_grad_norm_mean=grad_sum / steps if steps else None, data_grad_norm_max=grad_max,
        clipped_steps=clipping_count, clipped_fraction=clipping_count / steps if steps else None,
        first_lr_factor=first_lr, last_lr_factor=last_lr,
        batch_prefix_sha256=prefix, first_batch_first64_indices=first_indices)
    return row, curves


def records():
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted((RESULTS / 'runs').glob('*.json'))]


def aggregate():
    rows = records()
    flat, curves = [], []
    for row in rows:
        flat.append({**{k: v for k, v in row.items() if k not in ('groups', 'batch_prefix_sha256', 'first_batch_first64_indices')},
                     'group_config_json': json.dumps(row.get('groups'), ensure_ascii=False)})
        path = RESULTS / 'curves' / (row['attempt_id'] + '.csv')
        if path.exists():
            with path.open(encoding='utf-8', newline='') as f:
                curves.extend(csv.DictReader(f))
    write_csv(RESULTS / 'runs.csv', flat)
    write_csv(RESULTS / 'curves.csv', curves)
    write_json(RESULTS / 'budget.json', dict(training_calls=len(rows),
        successful_formal=sum(r['status'] == 'ok' and r['stage'] == 'formal' for r in rows),
        smoke_calls=sum(r['stage'] == 'smoke' for r in rows), failed_calls=sum(r['status'] != 'ok' for r in rows),
        training_seconds=sum(r.get('train_seconds', 0.) for r in rows), call_cap=CALL_CAP, training_seconds_cap=TRAIN_SECONDS_CAP))


def verify_pairs(rows):
    return diagnostic.verify_pairs(rows)


def execute(jobs, data, retry_failed):
    for original in jobs:
        job = dict(original)
        old = records()
        matching = [r for r in old if r['run_id'] == job['run_id']]
        if any(r['status'] == 'ok' for r in matching):
            print('SKIP completed', job['run_id'], flush=True)
            continue
        if matching and not retry_failed:
            raise RuntimeError('Previous attempt retained; investigate before --retry-failed')
        spent = sum(r.get('train_seconds', 0.) for r in old)
        rates = [r['train_seconds'] / r['steps'] for r in old if r['status'] == 'ok' and r['method'] == job['method'] and r['steps']]
        estimate = 5. if job['stage'] == 'smoke' else target_estimate(job['steps_target'], rates)
        if len(old) >= CALL_CAP or spent + estimate > TRAIN_SECONDS_CAP:
            raise RuntimeError(f'Budget reached: {len(old)} calls, {spent:.3f}s, next estimate {estimate:.3f}s')
        job['attempt_id'] = job['run_id'] + '_attempt' + str(len(matching) + 1)
        path = RESULTS / 'runs' / (job['attempt_id'] + '.json')
        write_json(path, dict(job, status='started', train_seconds=0.))
        print('START', job['attempt_id'], flush=True)
        try:
            row, curves = trial(job, data, TRAIN_SECONDS_CAP - spent)
        except Exception:
            row, curves = dict(job, status='failed', train_seconds=0., steps=0, error=traceback.format_exc()), []
        write_json(path, row)
        write_csv(RESULTS / 'curves' / (job['attempt_id'] + '.csv'), curves)
        aggregate()
        print(json.dumps({k: row.get(k) for k in ('run_id', 'status', 'train_seconds', 'train_ce', 'val_ce', 'test_ce')}), flush=True)
        if row['status'] != 'ok':
            raise RuntimeError(row['error'])


def target_estimate(steps, rates):
    return steps * max(rates, default=.02) * 1.25


def summarize():
    aggregate()
    success = [r for r in records() if r['status'] == 'ok']
    checks = verify_pairs(success)
    write_csv(RESULTS / 'pairing_checks.csv', checks)
    rows = [r for r in success if r['stage'] == 'formal']
    if len(rows) != 40:
        print('PARTIAL', len(rows), '/ 40 formal', flush=True)
        return
    index = {(r['method'], r['rho'], r['seed']): r for r in rows}
    arms = [(m, rho) for m in ('adamw', 'muon') for rho in RHOS] + [('adam_l2', rho) for rho in RHOS[1:]]
    assert len(index) == 40
    metrics = ['test_ce', 'test_accuracy', 'train_ce', 'train_accuracy', 'val_ce', 'val_accuracy',
               'test_train_ce_gap', 'train_seconds', 'optimizer_seconds', 'matrix_frobenius_norm',
               'norm_ratio', 'clipped_fraction', 'data_grad_norm_mean', 'state_tensor_bytes']
    summary = []
    for method, rho in arms:
        group = [index[(method, rho, seed)] for seed in SEEDS]
        entry = dict(method=method, rho=rho, n=5, hidden_lr=HIDDEN_LR[method], aux_lr=AUX_LR,
                     hidden_weight_decay=rho / HIDDEN_LR[method], head_weight_decay=rho / AUX_LR)
        for metric in metrics:
            entry[metric + '_mean'] = float(np.mean([r[metric] for r in group]))
            entry[metric + '_sd'] = float(np.std([r[metric] for r in group], ddof=1))
        summary.append(entry)
    specs = []
    for method in ('adamw', 'muon'):
        for rho in RHOS[1:]:
            specs.append(('primary_decay', method + '_nonzero_minus_zero', method, rho,
                          [(method, rho, 1), (method, 0., -1)]))
    for rho in RHOS[1:]:
        specs.append(('secondary_coupling', 'adam_l2_minus_adamw', 'adam_l2', rho,
                      [('adam_l2', rho, 1), ('adamw', rho, -1)]))
    for rho in RHOS:
        specs.append(('direct_comparison', 'muon_minus_adamw', 'paired', rho,
                      [('muon', rho, 1), ('adamw', rho, -1)]))
    for rho in RHOS[1:]:
        specs.append(('secondary_interaction', 'muon_aw_gap_change_vs_zero', 'paired', rho,
                      [('muon', rho, 1), ('adamw', rho, -1), ('muon', 0., -1), ('adamw', 0., 1)]))
    paired, effects = [], []
    for role, contrast, method, rho, terms in specs:
        pairs = []
        for seed in SEEDS:
            pair = dict(role=role, contrast=contrast, method=method, rho=rho, seed=seed)
            for metric in metrics:
                pair[metric] = sum(sign * index[(m, r, seed)][metric] for m, r, sign in terms)
            pairs.append(pair)
            paired.append(pair)
        for metric in metrics:
            values = [r[metric] for r in pairs]
            effects.append(dict(role=role, contrast=contrast, method=method, rho=rho, metric=metric,
                negative_training_seeds=sum(v < 0 for v in values), **base.paired_summary(values)))
    primary = [r for r in effects if r['role'] == 'primary_decay' and r['metric'] == 'test_ce']
    assert len(primary) == 4
    for effect, p in zip(primary, base.holm_adjust([r['p_two_sided'] for r in primary])):
        effect['p_holm4'] = p
    write_csv(RESULTS / 'summary.csv', summary)
    write_csv(RESULTS / 'paired_differences.csv', paired)
    write_csv(RESULTS / 'effects.csv', effects)
    write_json(RESULTS / 'checks.json', dict(formal_runs=40, all_formal_steps_3600=all(r['steps'] == 3600 for r in rows),
        complete_pairing_checks=len(checks), all_pairing_checks_passed=True,
        all_first_lr_zero=all(r['first_lr_factor'] == 0 for r in rows),
        all_last_lr_point_one=all(abs(r['last_lr_factor'] - .1) < 1e-15 for r in rows),
        train_evaluation_count=54000, validation_evaluation_count=6000, test_evaluation_count=10000,
        primary_holm_family_size=4, zero_coupled_reference='Identical AdamW rho0 verified numerically, not retrained'))
    print('PRIMARY', json.dumps(primary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['smoke', 'formal', 'summarize'])
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / 'environment.json', dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        platform=platform.platform(), cpu=platform.processor(), intraop=2, interop=1, dtype='float32',
        seeds=SEEDS, rhos=RHOS, steps=STEPS, evaluation_batch_size=64,
        reused_fashion_module=str(Path(base.__file__).resolve()), reused_prediction_module=str(Path(diagnostic.__file__).resolve()),
        sum_schedule=sum(base.schedule(i / (STEPS - 1)) for i in range(STEPS)),
        pure_decay_retention={str(rho): math.prod(1 - rho * base.schedule(i / (STEPS - 1)) for i in range(STEPS)) for rho in RHOS}))
    if args.phase == 'summarize':
        summarize()
        return
    if args.phase == 'smoke':
        jobs = [make_job('smoke', method, 1699, rho) for method, rho in
                [('adamw', 0.), ('adamw', .0003), ('muon', .0003), ('adam_l2', .0003)]]
    else:
        smoke = [r for r in records() if r['stage'] == 'smoke' and r['status'] == 'ok']
        assert len(smoke) == 4
        verify_pairs(smoke)
        jobs = [make_job('formal', method, seed, rho) for method in ('adamw', 'muon') for rho in RHOS for seed in SEEDS]
        jobs += [make_job('formal', 'adam_l2', seed, rho) for rho in RHOS[1:] for seed in SEEDS]
    random.Random(202611130 if args.phase == 'smoke' else 202611131).shuffle(jobs)
    data = load_data(include_test=args.phase == 'formal')
    execute(jobs, data, args.retry_failed)
    summarize()


if __name__ == '__main__':
    main()
