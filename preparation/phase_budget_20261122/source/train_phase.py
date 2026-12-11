"""Paired allocation of a fixed budget of Armijo decisions along AdamW and Muon training."""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'armijo_20261122/source'))
import train_armijo as previous
from slot_budget import SlotBudget

SEEDS = {'mnist': (66203,66221,66239,66247,66259), 'fashion': (66301,66317,66343,66359,66377)}
SMOKE = {'mnist':66179, 'fashion':66191}
GATES = ('rank_high','rank_low','random_clock')
POLICIES = ('fixed','early','middle','late','uniform','always') + GATES
METHODS = ('adamw','muon')
CHECKPOINT_POLICIES = ('fixed','early','uniform')
write_csv, write_json = previous.write_csv, previous.write_json


def scheduled(policy, slot):
    if policy == 'early': return slot <= 40
    if policy == 'middle': return 40 < slot <= 80
    if policy == 'late': return slot > 80
    if policy == 'uniform': return slot % 3 == 2
    if policy == 'always': return True
    if policy == 'fixed': return False
    raise ValueError(policy)


def draw_b(size, indices, seed, slot):
    rng = torch.Generator().manual_seed(seed + 2000000 + 10000000 * slot)
    mask = torch.ones(size,dtype=torch.bool)
    mask[indices] = False
    eligible = torch.arange(size)[mask]
    return eligible[torch.randperm(len(eligible),generator=rng)[:128]]


def load_data(dataset,out):
    config = previous.transfer.load_config()
    engine = previous.transfer.load_engine(config)
    engine.RESULTS = out
    if dataset == 'mnist':
        archive = previous.TRANSFER / config['results_dir']
        split_dir = archive
        data = previous.transfer.load_data(config,engine,include_test=False)
    else:
        archive = ROOT.parent/'next_research_20261114/results'
        split_dir = ROOT.parent/'coursework_completion_20261112/results'
        data = engine.load_data(include_test=False)
    assert 'test' not in data and len(data['validation'][1]) == 6000
    with np.load(out/'split_indices.npz') as a, np.load(split_dir/'split_indices.npz') as b:
        assert all(np.array_equal(a[k],b[k]) for k in ('train','validation'))
    spec = json.loads((archive/'frozen_configs.json').read_text(encoding='utf-8'))['selected']['steps']
    return engine,data,spec


def trial(out,engine,data,spec,dataset,seed,method,policy,steps):
    torch.manual_seed(seed)
    model = engine.base.FashionMLP()
    init = engine.base.initial_fingerprint(model)
    opts,_ = engine.build_optimizers(model,method,spec['hidden_lr'],spec['rho'])
    hidden = [p for name,p in model.named_parameters() if name in previous.HIDDEN]
    gen = torch.Generator().manual_seed(seed+100000)
    gate = SlotBudget(policy,seed) if policy in GATES else None
    ids = dict(dataset=dataset,method=method,policy=policy,seed=seed)
    curves,decisions,slots = [],[],[]
    train_digest = hashlib.sha256()
    score_s,host_s,val_s = 0.,0.,0.
    def evaluate(step):
        _,_,metrics = engine.predict(model,data['validation'])
        curves.append(dict(**ids,step=step,validation_ce=metrics['ce'],validation_accuracy=metrics['accuracy']))
    evaluate(0)
    started = time.perf_counter()
    for step in range(1,steps+1):
        slot = step//10
        possible = step%10 == 0 and (gate is not None or scheduled(policy,slot))
        if possible:
            old = [p.detach().clone() for p in hidden]
        factor = engine.base.schedule((step-1)/3599)
        tick = time.perf_counter()
        indices,_,grad_norm = engine.one_update(model,opts,data,gen,factor)
        host_s += time.perf_counter()-tick
        train_digest.update(indices.numpy().tobytes())
        active = possible
        if possible and gate is not None:
            active = gate.take(slot,float(grad_norm))
            slots.append(dict(**ids,step=step,slot=slot,**gate.last))
        if active:
            tick = time.perf_counter()
            ib = draw_b(len(data['train'][1]),indices,seed,slot)
            aa = tuple(x[indices] for x in data['train'])
            bb = tuple(x[ib] for x in data['train'])
            ev = previous.score_and_apply(model,hidden,old,1-factor*spec['rho'],aa,bb,'both1',check_grads=not decisions)
            score_s += time.perf_counter()-tick
            ev.update(**ids,step=step,slot=slot,grad_norm=float(grad_norm),
                      score_batch_a_indices=json.dumps(indices.tolist(),separators=(',',':')),
                      score_batch_b_indices=json.dumps(ib.tolist(),separators=(',',':')))
            decisions.append(ev)
        if step % 100 == 0 or step == steps:
            tick = time.perf_counter()
            evaluate(step)
            val_s += time.perf_counter()-tick
    train_s = time.perf_counter()-started-val_s
    final = curves[-1]
    if steps == 1200 and method == 'muon' and policy in CHECKPOINT_POLICIES:
        ckdir = out/'checkpoints'
        ckdir.mkdir(exist_ok=True)
        torch.save(dict(**ids,step=steps,spec=spec,validation_ce=final['validation_ce'],
                        model_state=model.state_dict(),optimizer_states=[o.state_dict() for o in opts],
                        generator_state=gen.get_state()),ckdir/f'{policy}_{seed}.pt')
    row = dict(**ids,steps=steps,status='ok',initialization=init,batch_sequence=train_digest.hexdigest(),
               final_parameter_fingerprint=engine.base.initial_fingerprint(model),test_accessed=False,
               decision_events=len(decisions),extra_forwards=5*len(decisions),
               extra_hidden_backward_passes=2*len(decisions),extra_scored_examples=1280*len(decisions),
               validation_ce=final['validation_ce'],validation_accuracy=final['validation_accuracy'],
               train_seconds=train_s,host_seconds=host_s,score_seconds=score_s,validation_seconds=val_s)
    return row,curves,decisions,slots


def append_csv(path,rows):
    if not rows: return
    first = not path.exists()
    with path.open('a',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if first: writer.writeheader()
        writer.writerows(rows)


def summarize(out,engine,rows,seeds):
    lookup={(r['method'],r['policy'],r['seed']):r for r in rows}
    summary,effects,pairs=[],[],[]
    for m in METHODS:
        for p in POLICIES:
            group=[lookup[m,p,s] for s in seeds]
            summary.append(dict(method=m,policy=p,n=len(group),**{k+'_mean':float(np.mean([r[k] for r in group]))
                for k in ['validation_ce','validation_accuracy','decision_events','train_seconds','score_seconds']}))
        contrasts=[('early','uniform','timing'),('rank_high','random_clock','adaptive'),
                   ('rank_high','rank_low','exploratory'),('rank_high','uniform','exploratory'),
                   ('early','late','exploratory'),('early','middle','exploratory'),('early','always','exploratory')]
        contrasts.extend((p,'fixed','exploratory') for p in POLICIES if p!='fixed')
        for l,r,family in contrasts:
            diffs=[]
            for s in seeds:
                a,b=lookup[m,l,s],lookup[m,r,s]
                diffs.append(a['validation_ce']-b['validation_ce'])
                pairs.append(dict(method=m,seed=s,left=l,right=r,validation_ce_difference=diffs[-1],
                                  validation_accuracy_difference=a['validation_accuracy']-b['validation_accuracy']))
            effects.append(dict(method=m,left=l,right=r,comparison=l+'_minus_'+r,family=family,negative_seeds=sum(d<0 for d in diffs),
                                **engine.base.paired_summary(diffs)))
    for family in ('timing','adaptive'):
        a=[v for v in effects if v['family']==family]
        for v,p in zip(a,engine.base.holm_adjust([v['p_two_sided'] for v in a])): v['p_holm2']=p
    for name,rr in [('summary',summary),('effects',effects),('paired_differences',pairs)]: write_csv(out/(name+'.csv'),rr)


def run(out,stage,dataset):
    if stage == 'smoke': out = out/'smoke'
    if (out/'runs.csv').exists(): raise FileExistsError(f'Existing run table: {out}')
    out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    engine,data,spec=load_data(dataset,out)
    write_json(out/'frozen_recipe.json',dict(dataset=dataset,selected=spec))
    seeds,steps=(SEEDS[dataset],1200) if stage=='full' else ((SMOKE[dataset],),30)
    if stage=='full':
        assert json.loads((out/'smoke/checks.json').read_text())['status']=='completed'
    jobs=[(s,m,p) for s in seeds for m in METHODS for p in POLICIES]
    random.Random(66203).shuffle(jobs)
    state=dict(dataset=dataset,stage=stage,status='running',completed_trials=0,total_trials=len(jobs))
    write_json(out/'queue.json',jobs)
    write_json(out/'status.json',state)
    rows=[]
    reference={}
    for s,m,p in jobs:
        row,curves,events,slots=trial(out,engine,data,spec[m],dataset,s,m,p,steps)
        n=steps//10
        if p in GATES:
            assert len(slots)==n
            assert all(sum(t['enabled'] for t in slots[i:i+3])==1 for i in range(0,n-2,3))
            expected=sum(t['enabled'] for t in slots)
            assert [t['slot'] for t in events]==[t['slot'] for t in slots if t['enabled']]
        else:
            expected=sum(scheduled(p,i) for i in range(1,n+1))
        assert len(events)==expected
        assert len(curves)==(13 if steps==1200 else 2)
        for ev in events:
            key=(s,ev['slot'])
            ab=(ev['score_batch_a_indices'],ev['score_batch_b_indices'])
            assert reference.setdefault(key,ab)==ab
            a,b=map(json.loads,ab)
            assert len(a)==len(b)==len(set(b))==128 and not set(a).intersection(b)
            ls=[[ev[f'loss_a_alpha_{x:g}'],ev[f'loss_b_alpha_{x:g}']] for x in previous.ALPHAS]
            assert ev['selected_alpha']==previous.select_alpha(ls,[ev['slope_a'],ev['slope_b']],'both1')
        rows.append(row)
        for name,rr in [('curves',curves),('decisions',events),('slots',slots),('runs',[row])]:
            append_csv(out/(name+'.csv'),rr)
        state.update(completed_trials=len(rows),wall_seconds=time.perf_counter()-started)
        write_json(out/'status.json',state)
        if len(rows)%10==0: print(json.dumps(state),flush=True)
    for s in seeds:
        g=[r for r in rows if r['seed']==s]
        assert len({r['initialization'] for r in g})==len({r['batch_sequence'] for r in g})==1
    if stage=='smoke':
        native_rows=[dict(r,policy='fixed1') for r in rows if r['policy']=='fixed']
        write_json(out/'native_replay.json',previous.native_replay(engine,data,spec,seeds[0],native_rows,steps,float('inf')))
    else:
        assert sum(r['decision_events'] for r in rows)==4000
        summarize(out,engine,rows,seeds)
    state.update(status='completed',wall_seconds=time.perf_counter()-started,decisions=sum(r['decision_events'] for r in rows))
    write_json(out/'checks.json',dict(**state,paired_training_sequences=True,paired_initialization=True,
               matched_batches_at_shared_slots=True,all_recomputed=True,disjoint_ab=True,gate_quota_verified=True,
               validation_points=13 if steps==1200 else 2,test_accessed=False))
    write_json(out/'status.json',state)
    print(json.dumps(state),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['mnist','fashion','all'],default='all')
    parser.add_argument('--stage',choices=['smoke','full','all'],default='all')
    parser.add_argument('--output',type=Path,default=ROOT,help='Parent of mnist and fashion output directories')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for ds in SEEDS if args.dataset=='all' else [args.dataset]:
        for phase in ('smoke','full') if args.stage=='all' else [args.stage]:
            run(args.output/ds,phase,ds)
