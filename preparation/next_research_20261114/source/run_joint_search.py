"""Bounded validation-only LR/rho search followed by selected/reference confirmation."""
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

ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT.parent
sys.path.insert(0,str(PREP/'group_decay_evaluation_20261113/source'))
import run_group_decay as prior
old, base = prior.old, prior.base
RESULTS=ROOT/'results'
METHODS=['adamw','muon']
GRIDS={'adamw':[.0015,.003,.006], 'muon':[.0025,.005,.01]}
RHOS=[0.,.0003]
DEV_SEEDS=[1901,1907]
CONFIRM_SEEDS=[1913,1931,1933,1949,1951]
BUDGETS={'steps':3600,'time':10.}
AUX_LR=.003
CALL_CAP,SECONDS_CAP=100,1200.
FRACTIONS=[0,150/3600,300/3600,600/3600,1200/3600,2400/3600,1.]
write_json,write_csv,predict,one_update=old.write_json,old.write_csv,old.predict,old.one_update


def build_optimizers(model,method,hidden_lr,rho):
    opts,description=old.build_optimizers(model,method,rho)
    for opt in opts:
        for group in opt.param_groups:
            lr=hidden_lr if group['label']=='hidden_matrix' else AUX_LR
            group.update(lr=lr,initial_lr=lr,weight_decay=0. if group['label']=='vector' else rho/lr)
    for group in description:
        lr=hidden_lr if group['label']=='hidden_matrix' else AUX_LR
        group.update(initial_lr=lr,weight_decay=0. if group['label']=='vector' else rho/lr)
    return opts,description


def load_data(include_test):
    destination=base.RESULTS
    base.RESULTS=RESULTS
    try: data=base.load_data(include_test)
    finally: base.RESULTS=destination
    with np.load(RESULTS/'split_indices.npz') as a,np.load(PREP/'coursework_completion_20261112/results/split_indices.npz') as b:
        assert np.array_equal(a['train'],b['train']) and np.array_equal(a['validation'],b['validation'])
    metadata=json.loads((RESULTS/'data_split.json').read_text(encoding='utf-8'))
    metadata.update(test_policy='Read only after frozen selection in confirm phase; no test during development or smoke',test_loaded_this_phase=include_test)
    write_json(RESULTS/'data_split.json',metadata)
    return data


def config_grid(method):
    return [dict(hidden_lr=lr,rho=rho,grid_index=i) for i,(lr,rho) in enumerate((lr,rho) for lr in GRIDS[method] for rho in RHOS)]


def make_job(stage,budget,method,seed,hidden_lr,rho):
    return dict(stage=stage,budget=budget,method=method,seed=seed,hidden_lr=hidden_lr,rho=rho,aux_lr=AUX_LR,
        run_id=f'{stage}_{budget}_{method}_s{seed}_h{hidden_lr:g}_rho{rho:g}')


def trial(job,data,available):
    torch.manual_seed(job['seed']);model=base.FashionMLP()
    opts,groups=build_optimizers(model,job['method'],job['hidden_lr'],job['rho'])
    generator=torch.Generator().manual_seed(job['seed']+100000)
    target=(20 if job['budget']=='steps' else .05) if job['stage']=='smoke' else BUDGETS[job['budget']]
    row=dict(job,groups=groups,budget_value=target,parameter_count=52650,batch_size=128,
        initial_parameter_sha256=base.initial_fingerprint(model),test_accessed=job['stage']=='confirm')
    curves,prefix=[],[];digest=hashlib.sha256();first_indices=None
    train_seconds=optimizer_seconds=last_step_seconds=grad_sum=grad_max=0.
    clipped=steps=0;next_point=1;first_lr=last_lr=None;retention=1.
    whole=time.perf_counter();tick=0.;in_step=False
    def point(fraction):
        logits,labels,metrics=predict(model,data['validation'])
        curves.append(dict(run_id=job['run_id'],stage=job['stage'],budget=job['budget'],method=job['method'],seed=job['seed'],
            hidden_lr=job['hidden_lr'],rho=job['rho'],checkpoint_fraction=fraction,step=steps,units=steps*128,
            train_seconds=train_seconds,val_ce=metrics['ce'],val_accuracy=metrics['accuracy']))
        return logits,labels,metrics
    val_logits,val_labels,last=point(0.)
    status,error='ok',None
    try:
        while steps<target if job['budget']=='steps' else train_seconds<target:
            if train_seconds+max(2*last_step_seconds,.02)>=available: raise RuntimeError('Training budget exhausted')
            tick=time.perf_counter();in_step=True
            progress=steps/(target-1) if job['budget']=='steps' else train_seconds/target
            factor=base.schedule(progress)
            indices,opt_seconds,grad_norm=one_update(model,opts,data,generator,factor)
            last_step_seconds=time.perf_counter()-tick;in_step=False
            train_seconds+=last_step_seconds;optimizer_seconds+=opt_seconds;steps+=1
            norm=float(grad_norm)
            if not math.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
            grad_sum+=norm;grad_max=max(grad_max,norm);clipped+=norm>1.
            digest.update(indices.numpy().tobytes());prefix.append(digest.hexdigest())
            if first_indices is None: first_indices=indices[:64].tolist();first_lr=factor
            last_lr=factor;retention*=1-job['rho']*factor
            completion=steps/target if job['budget']=='steps' else train_seconds/target
            if next_point<len(FRACTIONS) and completion>=FRACTIONS[next_point]:
                # One observation per actual update; multiple reached fractions do not create pseudo-observations.
                fraction=FRACTIONS[next_point]
                while next_point<len(FRACTIONS) and completion>=FRACTIONS[next_point]: next_point+=1
                val_logits,val_labels,last=point(fraction)
        if curves[-1]['step']!=steps: val_logits,val_labels,last=point(1.)
        if not all(torch.isfinite(p).all() for p in model.parameters()): raise FloatingPointError('Nonfinite final parameters')
        if job['stage']=='confirm':
            _,_,train_metrics=predict(model,data['train'])
            test_logits,test_labels,test_metrics=predict(model,data['test'])
            row.update({'train_'+k:v for k,v in train_metrics.items()});row.update({'test_'+k:v for k,v in test_metrics.items()})
            row['test_train_ce_gap']=test_metrics['ce']-train_metrics['ce']
            dest=RESULTS/'artifacts'/job['attempt_id'];dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/'predictions.npz',validation_logits=val_logits,validation_labels=val_labels,test_logits=test_logits,test_labels=test_labels)
            torch.save(dict(model_state_dict={n:p.detach().clone() for n,p in model.state_dict().items()},configuration=job),dest/'final_state.pt')
            row.update(logit_path=str((dest/'predictions.npz').resolve()),checkpoint_path=str((dest/'final_state.pt').resolve()))
    except Exception:
        if in_step: train_seconds+=time.perf_counter()-tick
        status,error='failed',traceback.format_exc()
    row.update(status=status,error=error,steps=steps,units=steps*128,train_seconds=train_seconds,optimizer_seconds=optimizer_seconds,
        val_ce=last['ce'],val_accuracy=last['accuracy'],elapsed_including_evaluations_exports=time.perf_counter()-whole,
        state_tensor_bytes=base.base.state_bytes(opts),first_lr_factor=first_lr,last_lr_factor=last_lr,
        clipped_fraction=clipped/steps if steps else None,data_grad_norm_mean=grad_sum/steps if steps else None,data_grad_norm_max=grad_max,
        nominal_retention=retention,**prior.group_norms(model),batch_prefix_sha256=prefix,first_batch_first64_indices=first_indices,
        time_budget_overshoot=max(0.,train_seconds-target) if job['budget']=='time' else 0.,last_step_seconds=last_step_seconds)
    return row,curves


def records(): return [json.loads(p.read_text(encoding='utf-8')) for p in sorted((RESULTS/'runs').glob('*.json'))]


def aggregate():
    rows=records();flat=[];curves=[]
    for r in rows:
        flat.append({**{k:v for k,v in r.items() if k not in ('groups','batch_prefix_sha256','first_batch_first64_indices')},'group_config_json':json.dumps(r.get('groups'))})
        f=RESULTS/'curves'/(r['attempt_id']+'.csv')
        if f.exists():
            with f.open(encoding='utf-8',newline='') as handle: curves.extend(csv.DictReader(handle))
    write_csv(RESULTS/'runs.csv',flat);write_csv(RESULTS/'curves.csv',curves)
    write_json(RESULTS/'budget.json',dict(training_calls=len(rows),successful_development=sum(r['stage']=='development' and r['status']=='ok' for r in rows),
        successful_confirm=sum(r['stage']=='confirm' and r['status']=='ok' for r in rows),smoke_calls=sum(r['stage']=='smoke' for r in rows),
        failed_calls=sum(r['status']!='ok' for r in rows),training_seconds=sum(r.get('train_seconds',0) for r in rows),call_cap=CALL_CAP,training_seconds_cap=SECONDS_CAP))


def execute(jobs,data,retry_failed=False):
    for job in jobs:
        rs=records();matches=[r for r in rs if r['run_id']==job['run_id']]
        if any(r['status']=='ok' for r in matches): continue
        if matches and not retry_failed: raise RuntimeError('Prior attempt retained; diagnose before retry')
        spent=sum(r.get('train_seconds',0.) for r in rs)
        rates=[r['train_seconds']/r['steps'] for r in rs if r['status']=='ok' and r['method']==job['method'] and r['steps']]
        estimate=.3 if job['stage']=='smoke' else (10.1 if job['budget']=='time' else old.target_estimate(3600,rates))
        if len(rs)>=CALL_CAP or spent+estimate>SECONDS_CAP: raise RuntimeError('Run budget reached before next job')
        job=dict(job,attempt_id=job['run_id']+'_attempt'+str(len(matches)+1))
        path=RESULTS/'runs'/(job['attempt_id']+'.json')
        write_json(path,dict(job,status='started',train_seconds=0.))
        print('START',job['attempt_id'],flush=True)
        try: row,curves=trial(job,data,SECONDS_CAP-spent)
        except Exception: row,curves=dict(job,status='failed',steps=0,train_seconds=0.,error=traceback.format_exc()),[]
        write_json(path,row);write_csv(RESULTS/'curves'/(job['attempt_id']+'.csv'),curves);aggregate()
        print(json.dumps({k:row.get(k) for k in ['run_id','status','steps','train_seconds','val_ce','test_ce']}),flush=True)
        if row['status']!='ok': raise RuntimeError(row['error'])


def select_configuration(rows):
    selected={};table=[]
    for budget in BUDGETS:
        selected[budget]={}
        for method in METHODS:
            candidates=[]
            for config in config_grid(method):
                rs=[r for r in rows if r['budget']==budget and r['method']==method and r['hidden_lr']==config['hidden_lr'] and r['rho']==config['rho']]
                if len(rs)!=2 or set(r['seed'] for r in rs)!=set(DEV_SEEDS): raise ValueError('Incomplete two-seed configuration')
                if any(r.get('test_accessed') or 'test_ce' in r for r in rs): raise ValueError('Test leaked into development')
                vals=np.array([r['val_ce'] for r in rs])
                candidates.append(dict(budget=budget,method=method,**config,val_ce_mean=float(vals.mean()),val_ce_sd=float(vals.std(ddof=1)),
                    development_runs=2,train_seconds_sum=sum(r['train_seconds'] for r in rs)))
            winner=min(candidates,key=lambda r:(r['val_ce_mean'],r['grid_index']))
            selected[budget][method]={k:winner[k] for k in ['hidden_lr','rho','grid_index','val_ce_mean']}
            for r in candidates: table.append(dict(r,selected=r['grid_index']==winner['grid_index']))
    return selected,table


def freeze_selection():
    rows=[r for r in records() if r['stage']=='development' and r['status']=='ok']
    assert len(rows)==48
    selected,table=select_configuration(rows)
    payload=dict(selected=selected,development_seeds=DEV_SEEDS,confirm_seeds=CONFIRM_SEEDS,
        criterion='Two-seed mean final validation CE; exact ties use fixed grid order',development_test_accessed=False,
        client_design_date='2026-11-14',client_execution_date='2026-11-15')
    f=RESULTS/'frozen_configs.json'
    if f.exists(): assert json.loads(f.read_text(encoding='utf-8'))==payload
    else: write_json(f,payload)
    write_csv(RESULTS/'validation_selection.csv',table)
    print('FROZEN',json.dumps(payload),flush=True)
    return payload


def confirm_jobs(config):
    jobs={};mapping=[]
    for budget in BUDGETS:
        for method in METHODS:
            for seed in CONFIRM_SEEDS:
                for role in ['selected','reference']:
                    c=config['selected'][budget][method] if role=='selected' else dict(hidden_lr=GRIDS[method][1],rho=.0003)
                    job=make_job('confirm',budget,method,seed,c['hidden_lr'],c['rho']);jobs[job['run_id']]=job
                    mapping.append(dict(budget=budget,method=method,seed=seed,role=role,recipe=role,run_id=job['run_id'],hidden_lr=c['hidden_lr'],rho=c['rho']))
    return list(jobs.values()),mapping


def summarize():
    aggregate();rows=[r for r in records() if r['status']=='ok']
    checks=base.verify_pairs(rows);write_csv(RESULTS/'pairing_checks.csv',checks)
    f=RESULTS/'confirmation_roles.csv'
    if not f.exists(): return
    with f.open(encoding='utf-8',newline='') as handle: mapping=list(csv.DictReader(handle))
    index={r['run_id']:r for r in rows if r['stage']=='confirm'}
    if not all(r['run_id'] in index for r in mapping): return
    expanded=[dict(index[r['run_id']],recipe=r['recipe'],role=r['recipe']) for r in mapping]
    metrics=['test_ce','test_accuracy','train_ce','val_ce','train_seconds','optimizer_seconds','steps','state_tensor_bytes','clipped_fraction']
    summary=[]
    for budget in BUDGETS:
        for method in METHODS:
            for recipe in ['selected','reference']:
                rs=[r for r in expanded if r['budget']==budget and r['method']==method and r['recipe']==recipe]
                out=dict(budget=budget,method=method,recipe=recipe,n=5,hidden_lr=rs[0]['hidden_lr'],rho=rs[0]['rho'])
                for metric in metrics:
                    x=np.array([r[metric] for r in rs]);out[metric+'_mean']=float(x.mean());out[metric+'_sd']=float(x.std(ddof=1))
                summary.append(out)
    arms={(r['budget'],r['method'],r['recipe'],r['seed']):r for r in expanded}
    effects=[];paired=[]
    for budget in BUDGETS:
        contrasts=[('muon_selected_minus_adamw_selected',('muon','selected'),('adamw','selected'))]
        contrasts.extend((method+'_selected_minus_reference',(method,'selected'),(method,'reference')) for method in METHODS)
        for contrast,a,b in contrasts:
            pr=[]
            for seed in CONFIRM_SEEDS:
                x,y=arms[(budget,*a,seed)],arms[(budget,*b,seed)]
                row=dict(budget=budget,contrast=contrast,seed=seed,same_physical_run=x['run_id']==y['run_id'])
                row.update({metric:x[metric]-y[metric] for metric in metrics});pr.append(row);paired.append(row)
            for metric in metrics:
                values=[r[metric] for r in pr]
                effects.append(dict(budget=budget,contrast=contrast,metric=metric,role='primary' if metric=='test_ce' else 'secondary',
                    same_configuration_all_seeds=all(r['same_physical_run'] for r in pr),negative_seeds=sum(x<0 for x in values),**base.paired_summary(values)))
    primary=[r for r in effects if r['role']=='primary'];assert len(primary)==6
    for r,p in zip(primary,base.holm_adjust([r['p_two_sided'] for r in primary])): r['p_holm6']=p
    write_csv(RESULTS/'summary.csv',summary);write_csv(RESULTS/'effects.csv',effects);write_csv(RESULTS/'paired_differences.csv',paired)
    write_csv(RESULTS/'confirmation_runs.csv',[{k:v for k,v in r.items() if k not in ('groups','batch_prefix_sha256','first_batch_first64_indices')} for r in expanded])
    write_json(RESULTS/'checks.json',dict(unique_confirm_runs=len(index),confirmation_role_rows=len(mapping),development_runs=48,primary_comparisons=6,
        complete_pairing_checks=len(checks),all_pairing_passed=True,development_test_accessed=False,
        same_config_role_reuse=len(mapping)-len(index),all_step_budget_complete=all(r['steps']==3600 for r in index.values() if r['budget']=='steps'),
        all_time_budget_complete=all(0<=r['time_budget_overshoot']<=r['last_step_seconds']+1e-9 for r in index.values() if r['budget']=='time')))
    print('PRIMARY',json.dumps(primary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['smoke','development','freeze','confirm','summarize']);parser.add_argument('--retry-failed',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(parents=True,exist_ok=True)
    write_json(RESULTS/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),intraop=2,interop=1,
        client_design_date='2026-11-14',client_execution_date='2026-11-15',hidden_lr_grid=GRIDS,rho_grid=RHOS,aux_lr=AUX_LR,budgets=BUDGETS,
        evaluation_batch_size=64,training_kernel=str(Path(old.__file__).resolve())))
    if args.phase=='summarize': summarize();return
    if args.phase=='freeze': freeze_selection();return
    if args.phase=='smoke': jobs=[make_job('smoke',budget,method,1899,GRIDS[method][1],.0003) for budget in BUDGETS for method in METHODS]
    elif args.phase=='development':
        assert len([r for r in records() if r['stage']=='smoke' and r['status']=='ok'])==4
        jobs=[make_job('development',budget,method,seed,c['hidden_lr'],c['rho']) for budget in BUDGETS for method in METHODS for seed in DEV_SEEDS for c in config_grid(method)]
    else:
        config=freeze_selection();jobs,mapping=confirm_jobs(config);write_csv(RESULTS/'confirmation_roles.csv',mapping)
    random.Random({'smoke':2026111401,'development':2026111402,'confirm':2026111403}[args.phase]).shuffle(jobs)
    data=load_data(include_test=args.phase=='confirm')
    execute(jobs,data,args.retry_failed);summarize()
    if args.phase=='development': freeze_selection()


if __name__=='__main__':main()
