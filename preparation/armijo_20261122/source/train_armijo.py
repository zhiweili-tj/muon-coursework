"""Paired, bounded Armijo interventions on frozen AdamW/Muon training recipes.

No argument prints the design. Explicit --execute smoke/full performs training.
The official test set is never loaded. Reproduce under a fresh --output root.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
TRANSFER = ROOT.parent / 'supplement_plan_20261115'
sys.path.insert(0, str(TRANSFER / 'source'))
import run_transfer as transfer

METHODS = ('adamw', 'muon')
ALPHAS = (0., 1., 2., 4., 8.)
HIDDEN = ('fc1.weight', 'fc2.weight')
C = 1e-4
SETTINGS = {
    'mnist': dict(seeds=(58013, 58027, 58031, 58043, 58049), smoke_seed=57991,
                  policies=('fixed1', 'current0', 'current1', 'mean0', 'mean1', 'both0', 'both1'), cap=850.),
    'fashion': dict(seeds=(59009, 59021, 59029, 59051, 59053), smoke_seed=58997,
                    policies=('fixed1', 'mean1', 'both1'), cap=330.),
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def design(dataset='mnist'):
    s = SETTINGS[dataset]
    return dict(dataset=dataset, seeds=s['seeds'], smoke_seed=s['smoke_seed'], methods=METHODS,
        policies=s['policies'], formal_trials=10*len(s['policies']), formal_steps=1200,
        smoke_trials=2*len(s['policies']), smoke_steps=20, smoke_native_replay_trials=2,
        schedule_steps=3600, decision_interval=10, alphas=ALPHAS, armijo_c=C,
        candidate_order=[8, 4, 2, 1], candidate_condition='alpha > base',
        fallback='base (0 or exact native 1)', slope='exact autograd g_hidden(base) dot signed native data increment',
        numeric_tolerance=0, score_dtype='FP32 CE/autograd; exported scalars and comparisons FP64',
        score_batch_A='current 128 actual training draws, with possible repeats',
        score_batch_B='128 unique train-pool indices excluding A, separate RNG seed+2000000',
        score_batches_independent_of_weights=False, training_rng='seed+100000',
        score_cost_per_decision='5 forwards each 256 samples; 2 hidden-gradient VJPs at base',
        validation_steps=[0, 300, 600, 900, 1200], validation_only=True, test_accessed=False,
        primary='both1 minus mean1 final validation CE; optimizer-wise paired seed tests, Holm2',
        formal_wall_cap_seconds=s['cap'], separate_smoke_wall_cap_seconds=45.)


def armijo_flags(losses, slopes, base):
    losses = np.asarray(losses, dtype=np.float64)
    slopes = np.asarray(slopes, dtype=np.float64)
    if losses.shape != (5, 2) or slopes.shape != (2,) or not np.isfinite(losses).all() or not np.isfinite(slopes).all():
        raise FloatingPointError('Expected finite 5x2 losses and two directional slopes')
    origin = losses[ALPHAS.index(float(base))]
    flags = np.zeros((5, 2), dtype=bool)
    means = np.zeros(5, dtype=bool)
    for i, alpha in enumerate(ALPHAS):
        if alpha > base:
            flags[i] = (slopes < 0) & (losses[i] <= origin + C*(alpha-base)*slopes)
            means[i] = slopes.mean() < 0 and losses[i].mean() <= origin.mean() + C*(alpha-base)*slopes.mean()
    return flags, means


def select_alpha(losses, slopes, policy):
    if policy == 'fixed1':
        return 1.
    base = float(policy[-1])
    flags, means = armijo_flags(losses, slopes, base)
    for i in range(len(ALPHAS)-1, -1, -1):
        if ALPHAS[i] <= base:
            continue
        passed = flags[i, 0] if policy.startswith('current') else means[i] if policy.startswith('mean') else flags[i].all()
        if passed:
            return ALPHAS[i]
    return base


def score_and_apply(model, hidden, old, decay_factor, batch_a, batch_b, policy, check_grads=False):
    """Auxiliary weights/state are already native-updated; only hidden is probed.

    A saved native FP32 value is copied for alpha=1, avoiding subtraction/addition
    reconstruction rounding. The signed d is native minus shrink-only hidden.
    autograd.grad returns fresh gradients without mutating existing .grad fields.
    """
    native = [p.detach().clone() for p in hidden]
    base_weights = [p*decay_factor for p in old]
    delta = [end-start for start, end in zip(base_weights, native)]
    def apply(alpha):
        with torch.no_grad():
            for p, start, end, d in zip(hidden, base_weights, native, delta):
                p.copy_(end if alpha == 1. else start+alpha*d)
    saved_grads = [None if p.grad is None else p.grad.clone() for p in model.parameters()] if check_grads else None
    base = float(policy[-1])
    x = torch.cat((batch_a[0], batch_b[0]))
    y = torch.cat((batch_a[1], batch_b[1]))
    batch_size = len(batch_a[1])
    assert len(batch_b[1]) == batch_size
    losses = np.empty((5, 2), dtype=np.float64)
    slopes = np.empty(2, dtype=np.float64)
    tick = time.perf_counter()
    apply(base)
    ce = F.cross_entropy(model(x), y, reduction='none').reshape(2, batch_size).mean(dim=1)
    losses[ALPHAS.index(base)] = ce.detach().numpy()
    for j in range(2):
        gradients = torch.autograd.grad(ce[j], hidden, retain_graph=(j == 0))
        # Dot products are accumulated in FP64; gradients and d are actual FP32 values.
        slopes[j] = sum(float((g.detach().double()*d.double()).sum()) for g, d in zip(gradients, delta))
    del gradients, ce
    with torch.no_grad():
        for i, alpha in enumerate(ALPHAS):
            if alpha == base:
                continue
            apply(alpha)
            losses[i] = F.cross_entropy(model(x), y, reduction='none').reshape(2, batch_size).mean(dim=1).numpy()
    selected = select_alpha(losses, slopes, policy)
    apply(selected)
    if saved_grads is not None:
        assert all(p.grad is None if g is None else torch.equal(p.grad, g) for p, g in zip(model.parameters(), saved_grads))
    score_seconds = time.perf_counter()-tick
    flags, means = armijo_flags(losses, slopes, base)
    event = dict(base_alpha=base, slope_a=float(slopes[0]), slope_b=float(slopes[1]),
        selected_alpha=selected, fallback=selected == base,
        hidden_increment_norm=math.sqrt(sum(float(d.double().square().sum()) for d in delta)),
        score_seconds=score_seconds, gradient_buffers_unchanged=check_grads)
    selected_index = ALPHAS.index(selected)
    event.update(selected_pass_a=bool(flags[selected_index, 0]), selected_pass_b=bool(flags[selected_index, 1]),
                 selected_pass_mean=bool(means[selected_index]))
    for i, a in enumerate(ALPHAS):
        event.update({f'loss_a_alpha_{a:g}':float(losses[i, 0]), f'loss_b_alpha_{a:g}':float(losses[i, 1]),
                      f'pass_a_alpha_{a:g}':bool(flags[i, 0]), f'pass_b_alpha_{a:g}':bool(flags[i, 1]),
                      f'pass_mean_alpha_{a:g}':bool(means[i])})
    return event


def unit_checks():
    losses = np.array([[(a-2)**2]*2 for a in ALPHAS], dtype=float)
    assert select_alpha(losses, [-4., -4.], 'current0') == 2.
    assert select_alpha(losses, [-2., -2.], 'both1') == 2.
    assert select_alpha(losses, [1., 1.], 'both1') == 1.
    assert select_alpha(losses, [-4., 1.], 'both0') == 0.
    assert select_alpha(losses, [-4., 1.], 'mean0') == 2.
    torch.manual_seed(112258)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2)).double()
    hidden = [model[0].weight]
    native = hidden[0].detach().clone()
    old = [native + .05*torch.randn_like(native)]
    delta = native-old[0]*.99
    aa = (torch.randn(8, 3, dtype=torch.float64), torch.arange(8)%2)
    bb = (torch.randn(8, 3, dtype=torch.float64), 1-torch.arange(8)%2)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    errors = []
    for policy in ('both0', 'both1'):
        with torch.no_grad(): hidden[0].copy_(native)
        event = score_and_apply(model, hidden, old, .99, aa, bb, policy, check_grads=True)
        b = float(policy[-1])
        for name, batch in [('a', aa), ('b', bb)]:
            vals = []
            for sign in (-1, 1):
                with torch.no_grad():
                    hidden[0].copy_(old[0]*.99 + (b+sign*1e-5)*delta)
                    vals.append(float(F.cross_entropy(model(batch[0]), batch[1])))
            errors.append(abs((vals[1]-vals[0])/2e-5-event['slope_'+name]))
    assert max(errors) < 1e-8
    return dict(status='passed',smooth_directional_difference_max_error=max(errors),
        both_base_points_checked=True,grad_buffers_unchanged=True,
        strict_negative_slope_checked=True,descending_scan_and_fallback_checked=True)


def audit_seeds(dataset):
    proposed = set(SETTINGS[dataset]['seeds']) | {SETTINGS[dataset]['smoke_seed']}
    previous = set()
    files = []
    for path in ROOT.parents[1].rglob('runs.csv'):
        if path.is_relative_to(ROOT):
            continue
        rows = read_rows(path)
        if rows and 'seed' in rows[0]:
            previous.update(int(r['seed']) for r in rows)
            files.append(str(path))
    assert not proposed.intersection(previous)
    return dict(proposed=sorted(proposed),previous=sorted(previous),overlap=[],examined_run_tables=files)


def trial(engine, data, spec, seed, method, policy, steps, deadline):
    started = time.perf_counter()
    row = dict(seed=seed, method=method, policy=policy, status='running', steps=0,
        host_seconds=0., sampling_seconds=0., score_seconds=0., validation_seconds=0., test_accessed=False)
    events, curves = [], []
    counts = Counter()
    train_digest, score_digest = hashlib.sha256(), hashlib.sha256()
    train_started = None
    try:
        torch.manual_seed(seed)
        model = engine.base.FashionMLP()
        row['initialization'] = engine.base.initial_fingerprint(model)
        opts, _ = engine.build_optimizers(model, method, spec['hidden_lr'], spec['rho'])
        hidden = [p for n, p in model.named_parameters() if n in HIDDEN]
        generator = torch.Generator().manual_seed(seed+100000)
        score_rng = torch.Generator().manual_seed(seed+2000000)
        def evaluate(step):
            tick = time.perf_counter()
            _, _, metrics = engine.predict(model, data['validation'])
            row['validation_seconds'] += time.perf_counter()-tick
            curves.append(dict(seed=seed, method=method, policy=policy, step=step,
                validation_ce=metrics['ce'], validation_accuracy=metrics['accuracy']))
            return metrics
        evaluate(0)
        train_started = time.perf_counter()
        validation_before = row['validation_seconds']
        for step in range(1, steps+1):
            if time.perf_counter() >= deadline:
                raise TimeoutError('Prespecified phase wall-time budget exhausted')
            factor = engine.base.schedule((step-1)/3599)
            searching = step%10 == 0 and policy != 'fixed1'
            if searching:
                old = [p.detach().clone() for p in hidden]
            tick = time.perf_counter()
            indices, _, grad_norm = engine.one_update(model, opts, data, generator, factor)
            row['host_seconds'] += time.perf_counter()-tick
            assert math.isfinite(float(grad_norm))
            train_digest.update(indices.numpy().tobytes())
            if searching:
                tick = time.perf_counter()
                keep = torch.ones(len(data['train'][1]), dtype=torch.bool)
                keep[indices] = False
                eligible = torch.arange(len(keep))[keep]
                score_indices = eligible[torch.randperm(len(eligible), generator=score_rng)[:128]]
                score_digest.update(score_indices.numpy().tobytes())
                batch_a = tuple(t[indices] for t in data['train'])
                batch_b = tuple(t[score_indices] for t in data['train'])
                row['sampling_seconds'] += time.perf_counter()-tick
                event = score_and_apply(model, hidden, old, 1.-factor*spec['rho'], batch_a, batch_b,
                    policy, check_grads=not events)
                row['score_seconds'] += event['score_seconds']
                event.update(seed=seed, method=method, policy=policy, step=step,
                    score_batch_a_indices=json.dumps(indices.tolist()), score_batch_b_indices=json.dumps(score_indices.tolist()))
                events.append(event)
                counts[event['selected_alpha']] += 1
            elif step%10 == 0:
                counts[1.] += 1
            row['steps'] = step
            if step%300 == 0 or step == steps:
                metrics = evaluate(step)
        row['train_seconds'] = time.perf_counter()-train_started-(row['validation_seconds']-validation_before)
        row.update(status='ok', validation_ce=metrics['ce'], validation_accuracy=metrics['accuracy'],
            final_parameter_fingerprint=engine.base.initial_fingerprint(model))
    except Exception:
        row.update(status='failed',error=traceback.format_exc(),train_seconds=0. if train_started is None else time.perf_counter()-train_started)
    row.update(elapsed_seconds=time.perf_counter()-started,batch_sequence=train_digest.hexdigest(),
        scoring_sequence=score_digest.hexdigest() if events else None,decision_events=len(events),
        extra_forwards=5*len(events),extra_hidden_backward_passes=2*len(events),
        extra_scored_examples=5*256*len(events),additional_score_sample_draws=128*len(events),
        fallback_count=sum(e['fallback'] for e in events),
        **{f'alpha_{a:g}_count':counts[a] for a in ALPHAS})
    return row, events, curves


def verify(rows, events, curves, seeds, policies, steps):
    assert len(rows) == len(seeds)*2*len(policies)
    assert all(r['status'] == 'ok' and r['steps'] == steps for r in rows)
    assert len({(r['seed'],r['method'],r['policy']) for r in rows}) == len(rows)
    for seed in seeds:
        group = [r for r in rows if r['seed'] == seed]
        assert len({r['initialization'] for r in group}) == len({r['batch_sequence'] for r in group}) == 1
        assert len({r['scoring_sequence'] for r in group if r['policy'] != 'fixed1'}) == 1
    for row in rows:
        n = 0 if row['policy'] == 'fixed1' else steps//10
        assert row['decision_events'] == n and row['extra_forwards'] == n*5
        assert row['extra_hidden_backward_passes'] == n*2
        assert sum(row[f'alpha_{a:g}_count'] for a in ALPHAS) == steps//10
    for e in events:
        losses = np.array([[e[f'loss_a_alpha_{a:g}'],e[f'loss_b_alpha_{a:g}']] for a in ALPHAS])
        assert select_alpha(losses, [e['slope_a'],e['slope_b']], e['policy']) == e['selected_alpha']
        aa,bb = json.loads(e['score_batch_a_indices']),json.loads(e['score_batch_b_indices'])
        assert len(aa) == len(bb) == len(set(bb)) == 128 and not set(aa).intersection(bb)
    assert len(curves) == len(rows)*(5 if steps == 1200 else 2)
    return dict(paired_initialization=True,paired_training_sequence=True,paired_scoring_sequence=True,
        scoring_batches_disjoint=True,all_decisions_recomputed=True,all_curves_complete=True,
        gradient_buffers_checked_first_decision_each_search_trial=True)


def summarize(engine, out, rows, seeds, policies):
    lookup = {(r['method'],r['seed'],r['policy']):r for r in rows}
    effects, diffrows, summary = [], [], []
    for method in METHODS:
        for policy in policies:
            group = [lookup[method,s,policy] for s in seeds]
            summary.append(dict(method=method,policy=policy,n=len(seeds),
                validation_ce_mean=float(np.mean([r['validation_ce'] for r in group])),
                validation_ce_sd=float(np.std([r['validation_ce'] for r in group],ddof=1)),
                validation_accuracy_mean=float(np.mean([r['validation_accuracy'] for r in group])),
                train_seconds_mean=float(np.mean([r['train_seconds'] for r in group])),
                host_seconds_mean=float(np.mean([r['host_seconds'] for r in group])),
                score_seconds_mean=float(np.mean([r['score_seconds'] for r in group])),
                fallback_count=sum(r['fallback_count'] for r in group),
                **{f'alpha_{a:g}_count':sum(r[f'alpha_{a:g}_count'] for r in group) for a in ALPHAS}))
        contrasts = [('both1',p) for p in policies if p != 'both1']
        for l,r in [('current1','current0'),('mean1','mean0'),('mean0','current0'),('both0','mean0'),('mean1','current1')]:
            if l in policies and r in policies and (l,r) not in contrasts:
                contrasts.append((l,r))
        for left,right in contrasts:
            ds = []
            for seed in seeds:
                l,r = lookup[method,seed,left],lookup[method,seed,right]
                d = l['validation_ce']-r['validation_ce']
                ds.append(d)
                diffrows.append(dict(method=method,seed=seed,left=left,right=right,validation_ce_difference=d,
                    validation_accuracy_difference=l['validation_accuracy']-r['validation_accuracy'],
                    train_seconds_difference=l['train_seconds']-r['train_seconds']))
            effects.append(dict(method=method,comparison=left+'_minus_'+right,
                family='primary' if (left,right) == ('both1','mean1') else 'descriptive',
                negative_seeds=sum(d < 0 for d in ds),**engine.base.paired_summary(ds)))
    primary = [r for r in effects if r['family'] == 'primary']
    for row,p in zip(primary,engine.base.holm_adjust([r['p_two_sided'] for r in primary])):
        row['p_holm2'] = p
    for name, table in [('summary',summary),('effects',effects),('paired_differences',diffrows)]:
        write_csv(out/(name+'.csv'),table)
    return primary


def native_replay(engine, data, spec, seed, rows, steps, deadline):
    audit = []
    for method in METHODS:
        started = time.perf_counter()
        torch.manual_seed(seed)
        model = engine.base.FashionMLP()
        opts,_ = engine.build_optimizers(model,method,spec[method]['hidden_lr'],spec[method]['rho'])
        generator = torch.Generator().manual_seed(seed+100000)
        for step in range(1,steps+1):
            if time.perf_counter() > deadline: raise TimeoutError('Smoke replay budget exhausted')
            engine.one_update(model,opts,data,generator,engine.base.schedule((step-1)/3599))
        actual = engine.base.initial_fingerprint(model)
        recorded = next(r['final_parameter_fingerprint'] for r in rows if r['method']==method and r['policy']=='fixed1')
        assert actual == recorded
        audit.append(dict(method=method,seed=seed,steps=steps,bitwise_final_state_match=True,
            elapsed_seconds=time.perf_counter()-started))
    return audit


def execute(stage, output_root, dataset='mnist'):
    settings = SETTINGS[dataset]
    out = output_root if stage == 'full' else output_root/'smoke'
    started = time.perf_counter()
    cap = settings['cap'] if stage == 'full' else 45.
    if (out/'status.json').exists():
        raise RuntimeError('Existing phase retained. Supply a fresh --output root; no implicit rerun.')
    if stage == 'full':
        prior = json.loads((output_root/'smoke/status.json').read_text(encoding='utf-8'))
        assert prior['status'] == 'completed' and prior['dataset'] == dataset
    state = dict(status='running',stage=stage,dataset=dataset,completed_trials=0)
    write_json(out/'protocol.json',design(dataset))
    write_json(out/'status.json',state)
    rows,events,curves = [],[],[]
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        write_json(out/'unit_checks.json',unit_checks())
        write_json(out/'seed_audit.json',audit_seeds(dataset))
        config = transfer.load_config()
        engine = transfer.load_engine(config)
        engine.RESULTS = out
        if dataset == 'mnist':
            archive = TRANSFER/config['results_dir']
            split_archive = archive
            data = transfer.load_data(config,engine,include_test=False)
        else:
            archive = ROOT.parent/'next_research_20261114/results'
            split_archive = ROOT.parent/'coursework_completion_20261112/results'
            data = engine.load_data(include_test=False)
        assert 'test' not in data
        with np.load(out/'split_indices.npz') as a, np.load(split_archive/'split_indices.npz') as b:
            assert all(np.array_equal(a[k],b[k]) for k in ('train','validation'))
        spec = json.loads((archive/'frozen_configs.json').read_text(encoding='utf-8'))['selected']['steps']
        write_json(out/'frozen_recipe.json',dict(dataset=dataset,archive=str(archive),selected=spec,
            aux_lr=engine.AUX_LR,validation_count=len(data['validation'][1]),training_count=len(data['train'][1])))
        seeds,steps = (settings['seeds'],1200) if stage == 'full' else ((settings['smoke_seed'],),20)
        policies = settings['policies']
        jobs = [(s,m,p) for s in seeds for m in METHODS for p in policies]
        random.Random(112258).shuffle(jobs)
        write_json(out/'queue.json',[dict(seed=s,method=m,policy=p) for s,m,p in jobs])
        for seed,method,policy in jobs:
            runid = f'{method}_s{seed}_{policy}'
            write_json(out/'attempts'/(runid+'.json'),dict(seed=seed,method=method,policy=policy,status='started'))
            row,choices,points = trial(engine,data,spec[method],seed,method,policy,steps,started+cap)
            row['dataset'] = dataset
            rows.append(row)
            events.extend(choices)
            curves.extend(points)
            write_json(out/'attempts'/(runid+'.json'),row)
            write_csv(out/'decision_records'/(runid+'.csv'),choices)
            write_csv(out/'runs.csv',rows)
            write_csv(out/'curves.csv',curves)
            state.update(completed_trials=len(rows),wall_seconds=time.perf_counter()-started)
            write_json(out/'status.json',state)
            print(json.dumps(dict(event='trial',dataset=dataset,stage=stage,completed=len(rows),total=len(jobs),
                seed=seed,method=method,policy=policy,status=row['status'],validation_ce=row.get('validation_ce'),
                train_seconds=row['train_seconds'],wall_seconds=state['wall_seconds'])),flush=True)
            if row['status'] != 'ok': raise RuntimeError(row['error'])
        write_csv(out/'decisions.csv',events)
        audit = verify(rows,events,curves,seeds,policies,steps)
        if stage == 'smoke':
            write_json(out/'native_replay.json',native_replay(engine,data,spec,seeds[0],rows,steps,started+cap))
        primary = summarize(engine,out,rows,seeds,policies) if stage == 'full' else []
        state.update(status='completed',wall_seconds=time.perf_counter()-started,decisions=len(events))
        assert state['wall_seconds'] < cap
        write_json(out/'checks.json',dict(state,**audit,formal_runs=len(rows) if stage=='full' else 0,
            failed_trials=0,steps_per_trial=steps,test_accessed=False,validation_count=len(data['validation'][1]),
            extra_forwards=sum(r['extra_forwards'] for r in rows),
            extra_hidden_backward_passes=sum(r['extra_hidden_backward_passes'] for r in rows),
            extra_scored_examples=sum(r['extra_scored_examples'] for r in rows),
            primary_family_size=2 if stage=='full' else 0))
        write_json(out/'budget.json',dict(wall_seconds=state['wall_seconds'],wall_cap_seconds=cap,
            calls=len(rows),native_replay_calls=2 if stage=='smoke' else 0,failed_calls=0,
            training_seconds=sum(r['train_seconds'] for r in rows),validation_seconds=sum(r['validation_seconds'] for r in rows)))
        write_json(out/'status.json',state)
        print(json.dumps(dict(state,primary=primary)),flush=True)
    except Exception:
        state.update(status='failed',wall_seconds=time.perf_counter()-started,error=traceback.format_exc())
        write_json(out/'status.json',state)
        write_json(out/'budget.json',dict(wall_seconds=state['wall_seconds'],wall_cap_seconds=cap,
            calls=len(rows),failed_calls=sum(r['status']!='ok' for r in rows),
            training_seconds=sum(r['train_seconds'] for r in rows)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',choices=['smoke','full'])
    parser.add_argument('--dataset',choices=list(SETTINGS),default='mnist')
    parser.add_argument('--output',type=Path,help='Fresh result root shared by smoke and full')
    args = parser.parse_args()
    output = args.output or ROOT/('training' if args.dataset=='mnist' else 'training_fashion')
    if args.execute:
        execute(args.execute,output.resolve(),args.dataset)
    else:
        print(json.dumps(dict(design(args.dataset),output_root=str(output.resolve())),indent=2,ensure_ascii=False))
