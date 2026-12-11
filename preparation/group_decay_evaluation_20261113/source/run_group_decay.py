"""Frozen two-by-two group decay experiment; no corruption in training."""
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

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT.parent
sys.path.insert(0, str(PREP / 'mainline_regularization_20261113/source'))
import run_regularization as old
base = old.base
RESULTS = ROOT / 'results'
SEEDS = [1801, 1811, 1823, 1831, 1847]
TARGETS = ['none', 'hidden_only', 'head_only', 'both']
METHODS = ['adamw', 'muon']
ENABLED_RHO = .0003
STEPS = 3600
CHECKPOINTS = [0, 150, 300, 600, 1200, 2400, 3600]
CALL_CAP, TRAIN_SECONDS_CAP = 48, 1200.
HIDDEN_LR = {'adamw': .003, 'muon': .005}
AUX_LR = .003
write_json, write_csv = old.write_json, old.write_csv
predict, one_update, verify_pairs = old.predict, old.one_update, old.verify_pairs


def group_rhos(target):
    if target not in TARGETS:
        raise ValueError(target)
    return (ENABLED_RHO if target in ('hidden_only', 'both') else 0.,
            ENABLED_RHO if target in ('head_only', 'both') else 0.)


def build_optimizers(model, method, target):
    # Reuse the previous exact optimizer construction, changing only the named group coefficients.
    opts, description = old.build_optimizers(model, method, ENABLED_RHO)
    hidden_rho, head_rho = group_rhos(target)
    rho_by_label = {'hidden_matrix': hidden_rho, 'aux_matrix': head_rho, 'vector': 0.}
    for opt in opts:
        for group in opt.param_groups:
            group['weight_decay'] = rho_by_label[group['label']] / group['initial_lr']
    for group in description:
        group['weight_decay'] = rho_by_label[group['label']] / group['initial_lr']
        group['peak_rho'] = rho_by_label[group['label']]
    return opts, description


def group_norms(model):
    hidden2 = head2 = 0.
    for name, p in model.named_parameters():
        if p.ndim < 2:
            continue
        value = float(p.detach().double().square().sum())
        if base.hidden_parameter(name):
            hidden2 += value
        else:
            head2 += value
    return dict(hidden_frobenius_norm=math.sqrt(hidden2), head_frobenius_norm=math.sqrt(head2),
                matrix_frobenius_norm=math.sqrt(hidden2 + head2))


def load_data(include_test):
    destination = base.RESULTS
    base.RESULTS = RESULTS
    try:
        data = base.load_data(include_test)
    finally:
        base.RESULTS = destination
    with np.load(RESULTS / 'split_indices.npz') as current, np.load(PREP / 'coursework_completion_20261112/results/split_indices.npz') as prior:
        assert np.array_equal(current['train'], prior['train'])
        assert np.array_equal(current['validation'], prior['validation'])
    metadata = json.loads((RESULTS / 'data_split.json').read_text(encoding='utf-8'))
    metadata.update(test_policy='Formal final model only, smoke never reads test', previous_split_verified_equal=True)
    write_json(RESULTS / 'data_split.json', metadata)
    return data


def make_job(stage, method, target, seed):
    hidden_rho, head_rho = group_rhos(target)
    return dict(stage=stage, method=method, decay_target=target, seed=seed,
                hidden_rho=hidden_rho, head_rho=head_rho, rho=max(hidden_rho, head_rho),
                hidden_lr=HIDDEN_LR[method], aux_lr=AUX_LR, budget='steps',
                steps_target=20 if stage == 'smoke' else STEPS,
                run_id=f'{stage}_{method}_{target}_s{seed}')


def trial(job, data, available):
    torch.manual_seed(job['seed'])
    model = base.FashionMLP()
    opts, description = build_optimizers(model, job['method'], job['decay_target'])
    generator = torch.Generator().manual_seed(job['seed'] + 100000)
    initial_norms = group_norms(model)
    row = dict(job, groups=description, initial_parameter_sha256=base.initial_fingerprint(model),
               hidden_weight_decay=job['hidden_rho'] / job['hidden_lr'],
               head_weight_decay=job['head_rho'] / AUX_LR, bias_weight_decay=0.)
    row.update({'initial_' + key: value for key, value in initial_norms.items()})
    curves, prefix = [], []
    digest = hashlib.sha256()
    first_indices = None
    train_seconds = optimizer_seconds = grad_sum = grad_max = 0.
    clipped_steps = steps = 0
    last_step_seconds = 0.
    first_lr = last_lr = None
    nominal_hidden = nominal_head = 1.
    target_steps = job['steps_target']
    checkpoints = [0, 5, 10, 15, 20] if job['stage'] == 'smoke' else CHECKPOINTS
    whole_start = time.perf_counter()
    tick, in_step = 0., False

    def point():
        logits, labels, metrics = predict(model, data['validation'])
        curves.append(dict(run_id=job['run_id'], stage=job['stage'], method=job['method'],
            decay_target=job['decay_target'], seed=job['seed'], hidden_rho=job['hidden_rho'], head_rho=job['head_rho'],
            step=steps, units=steps * 128, train_seconds=train_seconds, val_ce=metrics['ce'],
            val_accuracy=metrics['accuracy'], **group_norms(model)))
        return logits, labels, metrics

    val_logits, val_labels, last = point()
    status, error = 'ok', None
    try:
        for step in range(1, target_steps + 1):
            if train_seconds + max(2 * last_step_seconds, .05) >= available:
                raise RuntimeError('Training budget exhausted before next complete step')
            tick = time.perf_counter()
            in_step = True
            factor = base.schedule((step - 1) / (target_steps - 1))
            indices, opt_seconds, data_grad_norm = one_update(model, opts, data, generator, factor)
            last_step_seconds = time.perf_counter() - tick
            in_step = False
            train_seconds += last_step_seconds
            optimizer_seconds += opt_seconds
            steps = step
            # Reuse returned gradient norm; diagnostics are excluded from training time.
            norm = float(data_grad_norm)
            if not math.isfinite(norm):
                raise FloatingPointError('Nonfinite data gradient norm')
            grad_sum += norm
            grad_max = max(grad_max, norm)
            clipped_steps += norm > 1.
            digest.update(indices.numpy().tobytes())
            prefix.append(digest.hexdigest())
            if first_indices is None:
                first_indices, first_lr = indices[:64].tolist(), factor
            last_lr = factor
            nominal_hidden *= 1 - job['hidden_rho'] * factor
            nominal_head *= 1 - job['head_rho'] * factor
            if step in checkpoints:
                val_logits, val_labels, last = point()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite final parameters')
        payload = dict(validation_logits=val_logits, validation_labels=val_labels)
        if job['stage'] == 'formal':
            _, _, train_metrics = predict(model, data['train'])
            row.update({'train_' + k: v for k, v in train_metrics.items()})
            test_logits, test_labels, test_metrics = predict(model, data['test'])
            payload.update(test_logits=test_logits, test_labels=test_labels)
            row.update({'test_' + k: v for k, v in test_metrics.items()})
            row['test_train_ce_gap'] = test_metrics['ce'] - train_metrics['ce']
        destination = RESULTS / 'artifacts' / job['attempt_id']
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / 'predictions.npz', **payload)
        torch.save(dict(model_state_dict={n: p.detach().clone() for n, p in model.state_dict().items()}, configuration=job),
                   destination / 'final_state.pt')
        row.update(logit_path=str((destination / 'predictions.npz').resolve()), checkpoint_path=str((destination / 'final_state.pt').resolve()))
    except Exception:
        if in_step:
            train_seconds += time.perf_counter() - tick
        status, error = 'failed', traceback.format_exc()
    final_norms = group_norms(model)
    row.update(final_norms)
    row.update(status=status, error=error, steps=steps, units=steps * 128, train_seconds=train_seconds,
        optimizer_seconds=optimizer_seconds, elapsed_including_evaluations_exports=time.perf_counter() - whole_start,
        val_ce=last['ce'], val_accuracy=last['accuracy'], state_tensor_bytes=base.base.state_bytes(opts),
        norm_ratio=final_norms['matrix_frobenius_norm'] / initial_norms['matrix_frobenius_norm'],
        nominal_hidden_retention=nominal_hidden, nominal_head_retention=nominal_head,
        data_grad_norm_mean=grad_sum / steps if steps else None, data_grad_norm_max=grad_max,
        clipped_steps=clipped_steps, clipped_fraction=clipped_steps / steps if steps else None,
        first_lr_factor=first_lr, last_lr_factor=last_lr, batch_prefix_sha256=prefix, first_batch_first64_indices=first_indices)
    return row, curves


def records():
    return [json.loads(path.read_text(encoding='utf-8')) for path in sorted((RESULTS / 'runs').glob('*.json'))]


def aggregate():
    rows, flat, curves = records(), [], []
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


def execute(jobs, data, retry_failed):
    for original in jobs:
        job = dict(original)
        prior = records()
        matching = [r for r in prior if r['run_id'] == job['run_id']]
        if any(r['status'] == 'ok' for r in matching):
            print('SKIP completed', job['run_id'], flush=True)
            continue
        if matching and not retry_failed:
            raise RuntimeError('Retained prior attempt; inspect before --retry-failed')
        spent = sum(r.get('train_seconds', 0.) for r in prior)
        rates = [r['train_seconds'] / r['steps'] for r in prior if r['status'] == 'ok' and r['method'] == job['method'] and r['steps']]
        estimate = 5. if job['stage'] == 'smoke' else old.target_estimate(job['steps_target'], rates)
        if len(prior) >= CALL_CAP or spent + estimate > TRAIN_SECONDS_CAP:
            raise RuntimeError(f'Budget reached: calls={len(prior)}, seconds={spent:.3f}, next estimate={estimate:.3f}')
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


def summarize():
    aggregate()
    success = [r for r in records() if r['status'] == 'ok']
    checks = verify_pairs(success)
    write_csv(RESULTS / 'pairing_checks.csv', checks)
    rows = [r for r in success if r['stage'] == 'formal']
    if len(rows) != 40:
        print('PARTIAL', len(rows), '/ 40 formal', flush=True)
        return
    index = {(r['method'], r['decay_target'], r['seed']): r for r in rows}
    assert len(index) == 40
    metrics = ['test_ce', 'test_accuracy', 'train_ce', 'train_accuracy', 'val_ce', 'val_accuracy',
        'test_train_ce_gap', 'train_seconds', 'optimizer_seconds', 'matrix_frobenius_norm',
        'hidden_frobenius_norm', 'head_frobenius_norm', 'norm_ratio', 'clipped_fraction',
        'data_grad_norm_mean', 'state_tensor_bytes']
    summary = []
    for method in METHODS:
        for target in TARGETS:
            group = [index[(method, target, seed)] for seed in SEEDS]
            hr, orho = group_rhos(target)
            row = dict(method=method, decay_target=target, n=5, hidden_rho=hr, head_rho=orho,
                       hidden_lr=HIDDEN_LR[method], aux_lr=AUX_LR)
            for metric in metrics:
                row[metric + '_mean'] = float(np.mean([r[metric] for r in group]))
                row[metric + '_sd'] = float(np.std([r[metric] for r in group], ddof=1))
            summary.append(row)
    specs = []
    for method in METHODS:
        for target in ('hidden_only', 'head_only', 'both'):
            specs.append(('primary_group', target + '_minus_none', method, target,
                          [(method, target, 1), (method, 'none', -1)]))
        specs.append(('secondary_interaction', 'both_minus_hidden_minus_head_plus_none', method, 'interaction',
                      [(method, 'both', 1), (method, 'hidden_only', -1), (method, 'head_only', -1), (method, 'none', 1)]))
        for target in ('hidden_only', 'head_only'):
            specs.append(('secondary_candidate', target + '_minus_both', method, target,
                          [(method, target, 1), (method, 'both', -1)]))
    for target in TARGETS:
        specs.append(('direct_comparison', 'muon_minus_adamw', 'paired', target,
                      [('muon', target, 1), ('adamw', target, -1)]))
    paired, effects = [], []
    for role, contrast, method, target, terms in specs:
        group_pairs = []
        for seed in SEEDS:
            row = dict(role=role, contrast=contrast, method=method, decay_target=target, seed=seed)
            for metric in metrics:
                row[metric] = sum(sign * index[(m, group, seed)][metric] for m, group, sign in terms)
            paired.append(row)
            group_pairs.append(row)
        for metric in metrics:
            values = [r[metric] for r in group_pairs]
            effects.append(dict(role=role, contrast=contrast, method=method, decay_target=target, metric=metric,
                negative_training_seeds=sum(x < 0 for x in values), **base.paired_summary(values)))
    primary = [r for r in effects if r['role'] == 'primary_group' and r['metric'] == 'test_ce']
    assert len(primary) == 6
    for row, adjusted in zip(primary, base.holm_adjust([r['p_two_sided'] for r in primary])):
        row['p_holm6'] = adjusted
    write_csv(RESULTS / 'summary.csv', summary)
    write_csv(RESULTS / 'paired_differences.csv', paired)
    write_csv(RESULTS / 'effects.csv', effects)
    write_json(RESULTS / 'checks.json', dict(formal_runs=40, all_formal_steps_3600=all(r['steps'] == STEPS for r in rows),
        complete_pairing_checks=len(checks), all_pairing_checks_passed=True,
        all_first_lr_zero=all(r['first_lr_factor'] == 0 for r in rows),
        all_last_lr_point_one=all(abs(r['last_lr_factor'] - .1) < 1e-15 for r in rows),
        train_evaluation_count=54000, validation_evaluation_count=6000, test_evaluation_count=10000,
        primary_holm_family_size=6, historical_runs_reused=0))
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
        seeds=SEEDS, targets=TARGETS, enabled_rho=ENABLED_RHO, steps=STEPS, evaluation_batch_size=64,
        reused_training_kernel=str(Path(old.__file__).resolve()), reused_fashion_model=str(Path(base.__file__).resolve()),
        sum_schedule=sum(base.schedule(i / (STEPS - 1)) for i in range(STEPS)),
        enabled_group_nominal_retention=math.prod(1 - ENABLED_RHO * base.schedule(i / (STEPS - 1)) for i in range(STEPS))))
    if args.phase == 'summarize':
        summarize()
        return
    if args.phase == 'smoke':
        jobs = [make_job('smoke', method, target, 1799) for method in METHODS for target in ('hidden_only', 'head_only')]
    else:
        smoke = [r for r in records() if r['stage'] == 'smoke' and r['status'] == 'ok']
        assert len(smoke) == 4
        verify_pairs(smoke)
        jobs = [make_job('formal', method, target, seed) for method in METHODS for target in TARGETS for seed in SEEDS]
    random.Random(202611132 if args.phase == 'smoke' else 202611133).shuffle(jobs)
    data = load_data(include_test=args.phase == 'formal')
    execute(jobs, data, args.retry_failed)
    summarize()


if __name__ == '__main__':
    main()
