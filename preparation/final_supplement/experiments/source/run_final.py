"""Frozen final supplement: genuine split-rate AdamW and matched nonzero decay."""
import argparse,csv,json,math,random,time,platform,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import base_experiment as base

ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results'; PREP=ROOT.parents[1]
V2=PREP/'supplement/experiments/results'
DEV=[211,223];CONFIRM=[301,307,311,313,317];GRID=[.003,.009,.018,.036,.072]
STEPS=900;AUX=.036;RMS=.045

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def factor(step):
    return step/90 if step<=90 else .1+.45*(1+math.cos(math.pi*(step-90)/810))

def load_data():
    raw=(PREP/'experiments/data/tinyshakespeare.txt').read_text(encoding='utf-8');n=len(raw)
    bounds=[0,int(.9*n),int(.95*n),n];parts=[raw[bounds[i]:bounds[i+1]] for i in range(3)]
    vocab=sorted(set(parts[0]));lookup={c:i for i,c in enumerate(vocab)}
    tokens=[torch.tensor([lookup.get(c,len(vocab)) for c in part]) for part in parts]
    def windows(t):
        ix=torch.linspace(0,len(t)-65,256).long()[:,None]+torch.arange(65)
        z=t[ix];return z[:,:-1],z[:,1:]
    return dict(train=tokens[0],validation=windows(tokens[1]),test=windows(tokens[2]),vocab=len(vocab)+1)

def build(model,method,hidden_lr,decay=False):
    hidden=[];aux2=[];scalar=[]
    for name,p in model.named_parameters():
        if base.is_hidden(name,p):hidden.append(p)
        elif p.ndim>=2:aux2.append(p)
        else:scalar.append(p)
    groups=[dict(params=aux2,lr=AUX,weight_decay=.01 if decay else 0,label='aux_matrix'),
            dict(params=scalar,lr=AUX,weight_decay=0,label='vector')]
    if method=='adamw':
        groups.insert(0,dict(params=hidden,lr=hidden_lr,weight_decay=.00036/hidden_lr if decay else 0,label='hidden_matrix'))
    adam=torch.optim.AdamW(groups,lr=AUX,betas=(.9,.95),eps=1e-8,foreach=False)
    opts=[adam]
    if method=='rms':
        muon=base.Muon(hidden,hidden_lr,'rms',.00036/hidden_lr if decay else 0)
        muon.param_groups[0]['label']='hidden_matrix';opts.append(muon)
    description=[]
    for opt in opts:
        for g in opt.param_groups:
            g['initial_lr']=g['lr']
            description.append(dict(optimizer=type(opt).__name__,label=g['label'],lr=g['lr'],
                                    weight_decay=g['weight_decay'],parameters=sum(p.numel() for p in g['params']),
                                    tensors=len(g['params'])))
    return opts,description

def update(model,opts,data,generator,step):
    model.train();x,y=base.batch_for('text',data,generator);model.zero_grad(set_to_none=True)
    z=model(x);loss=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten())
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
    for opt in opts:
        for g in opt.param_groups:g['lr']=g['initial_lr']*factor(step)
    started=time.perf_counter()
    for opt in opts:opt.step()
    return time.perf_counter()-started

def contracts(data):
    torch.manual_seed(818);a=base.TextModel(data['vocab'])
    torch.manual_seed(818);b=base.TextModel(data['vocab'])
    oa=base.optimizers(a,'adamw',AUX,AUX,False);ob,desc=build(b,'adamw',AUX,False)
    ga=torch.Generator().manual_seed(100818);gb=torch.Generator().manual_seed(100818)
    maxdiff=0.
    for step in range(1,7):
        update(a,oa,data,ga,step);update(b,ob,data,gb,step)
        maxdiff=max(maxdiff,max((x-y).abs().max().item() for x,y in zip(a.parameters(),b.parameters())))
    assert maxdiff<=2e-7,maxdiff
    for method,lr in [('adamw',.009),('adamw',AUX),('rms',RMS)]:
        model=base.TextModel(data['vocab']);opts,groups=build(model,method,lr,True)
        listed=[p for op in opts for group in op.param_groups for p in group['params']]
        assert len(listed)==len(list(model.parameters())) and len({id(p) for p in listed})==len(listed)
        for g in groups:
            if g['label']=='hidden_matrix':assert g['lr']==lr
            if g['label']=='vector':assert g['weight_decay']==0
            else:assert abs(g['lr']*g['weight_decay']-.00036)<1e-15
    # Same incoming gradients: changing hidden lr must change hidden updates,
    # while keeping auxiliary updates equal.
    torch.manual_seed(919);a=base.TextModel(data['vocab'])
    torch.manual_seed(919);b=base.TextModel(data['vocab'])
    oa,_=build(a,'adamw',.009);ob,_=build(b,'adamw',.018)
    before={n:p.detach().clone() for n,p in a.named_parameters()}
    for pa,pb in zip(a.parameters(),b.parameters()):pa.grad=torch.ones_like(pa);pb.grad=torch.ones_like(pb)
    for op in oa+ob:op.step()
    ratio_errors=[]
    for (n,pa),(_,pb) in zip(a.named_parameters(),b.named_parameters()):
        if base.is_hidden(n,pa):ratio_errors.append(float(((before[n]-pb)-2*(before[n]-pa)).abs().max()))
        else:assert torch.equal(pa,pb)
    assert max(ratio_errors)<2e-7
    keep=math.prod(1-.00036*factor(t) for t in range(1,901))
    # Test the whole shrink schedule on isolated scalar magnitudes, without data loss.
    reference=1.;mapped_a=1.;mapped_m=1.
    for t in range(1,901):
        reference*=1-.00036*factor(t)
        mapped_a*=1-.009*factor(t)*(.00036/.009)
        mapped_m*=1-RMS*factor(t)*(.00036/RMS)
    assert abs(reference-mapped_a)<1e-13 and abs(reference-mapped_m)<1e-13
    base.dump_json(R/'contracts.json',dict(six_step_grouped_vs_original_max_abs_difference=maxdiff,
        independent_hidden_lr_update_error=max(ratio_errors),coverage_no_duplicates=True,
        matched_nominal_shrinkage=True,pure_decay_retention_900=keep,groups_equal_lr=desc))

def trial(method,seed,lr,data,stage,smoke=False):
    torch.manual_seed(seed);model=base.TextModel(data['vocab'])
    decay=stage=='matched_decay';opts,description=build(model,method,lr,decay)
    generator=torch.Generator().manual_seed(seed+100000);steps=30 if smoke else STEPS
    run_id=f'{stage}_{method}_s{seed}_h{lr:g}_a{AUX:g}'
    history=[];train_time=0.;opt_time=0.;last=base.evaluate(model,data['validation'])
    def point(step):history.append(dict(run_id=run_id,stage=stage,method=method,seed=seed,step=step,
        units=step*1024,train_seconds=train_time,val_ce=last['ce'],val_accuracy=last['accuracy'],origin='new'))
    point(0);overall=time.perf_counter();status='ok';step=0
    try:
        for step in range(1,steps+1):
            start=time.perf_counter();opt_time+=update(model,opts,data,generator,step);train_time+=time.perf_counter()-start
            if step%50==0 or step==steps:last=base.evaluate(model,data['validation']);point(step)
    except FloatingPointError:
        status='nonfinite';last={'ce':float('inf'),'accuracy':0.}
        with (R/'failures.log').open('a',encoding='utf-8') as f:f.write(run_id+'\n'+traceback.format_exc())
    row=dict(run_id=run_id,stage=stage,method=method,seed=seed,status=status,aux_lr=AUX,matrix_lr=lr,
        steps=step,units=step*1024,val_ce=last['ce'],val_accuracy=last['accuracy'],train_seconds=train_time,
        optimizer_seconds=opt_time,elapsed_including_validation=time.perf_counter()-overall,
        state_tensor_bytes=base.state_bytes(opts),parameter_count=sum(p.numel() for p in model.parameters()),
        group_config_json=json.dumps(description),origin='new',source_run_id='',source_file='')
    if stage in ['confirm_zero','matched_decay'] and status=='ok':
        row.update({'test_'+k:v for k,v in base.evaluate(model,data['test']).items()})
    print(json.dumps(row),flush=True);return row,history

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    data=load_data();contracts(data)
    if args.smoke:
        rows=[trial(m,999,.036 if m=='adamw' else RMS,data,'smoke',True)[0] for m in ['adamw','rms']]
        base.dump_csv(R/'smoke.csv',rows);return
    if (R/'new_runs.csv').exists():raise RuntimeError('New results exist; do not overwrite')
    old=read(V2/'runs.csv');oldcurves=read(V2/'learning_curves.csv');new=[];used=[];curves=[]
    smoke=read(R/'smoke.csv');total=sum(float(r['train_seconds']) for r in smoke)
    estimate=max(float(r['train_seconds'])/30*900 for r in smoke)
    base.dump_json(R/'metadata.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        cpu=platform.processor(),intraop=2,interop=1,dev=DEV,confirmation=CONFIRM,hidden_grid=GRID,
        fixed_aux_lr=AUX,rms_lr=RMS,steps=900,scope='post-hoc controlled supplement on already inspected dataset'))
    def save():
        base.dump_csv(R/'new_runs.csv',new);base.dump_csv(R/'used_runs.csv',used);base.dump_csv(R/'learning_curves.csv',curves)
        base.dump_json(R/'budget.json',dict(new_formal_calls=len(new),smoke_calls=len(smoke),
            reused_records=sum(r['origin']=='reused' for r in used),new_training_seconds=total,
            failed_formal=sum(r['status']!='ok' for r in new),new_formal_cap=25,training_seconds_cap=1500))
    def reuse(row,stage):
        entry=dict(row);entry.update(run_id='reuse_'+stage+'_'+row['run_id'],stage=stage,origin='reused',
                                     source_run_id=row['run_id'],source_file=str(V2/'runs.csv'))
        model=base.TextModel(data['vocab']);_,groups=build(model,row['method'],float(row['matrix_lr']),False)
        entry['group_config_json']=json.dumps(groups);used.append(entry)
        for h in oldcurves:
            if h['run_id']==row['run_id']:
                rec=dict(h);rec.update(run_id=entry['run_id'],stage=stage,origin='reused');curves.append(rec)
        save()
    def execute(method,seed,lr,stage):
        nonlocal total,estimate
        if len(new)>=25 or total+estimate*1.25>1500:raise RuntimeError('Budget limit reached')
        row,h=trial(method,seed,lr,data,stage);total+=row['train_seconds'];estimate=max(estimate,row['train_seconds'])
        new.append(row);used.append(row);curves.extend(h);save()
        if stage!='development' and row['status']!='ok':raise RuntimeError('Confirmation failed; stop')
    for row in old:
        if row['stage']=='development' and row['method']=='adamw' and float(row['matrix_lr'])==AUX:reuse(row,'development')
    jobs=[(seed,lr) for seed in DEV for lr in GRID if lr!=AUX];random.Random(20261029).shuffle(jobs)
    for seed,lr in jobs:execute('adamw',seed,lr,'development')
    selected=[]
    for lr in GRID:
        rr=[r for r in used if r['stage']=='development' and float(r['matrix_lr'])==lr]
        assert len(rr)==2
        selected.append(dict(matrix_lr=lr,aux_lr=AUX,val_ce_mean=float(np.mean([float(r['val_ce']) for r in rr])),
                             val_ce_sd=float(np.std([float(r['val_ce']) for r in rr],ddof=1)),n=2))
    chosen=min(selected,key=lambda r:r['val_ce_mean'])['matrix_lr']
    if not math.isfinite(min(r['val_ce_mean'] for r in selected)):raise RuntimeError('All development failed')
    base.dump_csv(R/'validation_selection.csv',selected)
    base.dump_json(R/'frozen_configs.json',dict(adamw_hidden_lr=chosen,aux_lr=AUX,rms_hidden_lr=RMS,
        reference_decay_product=.00036,adamw_hidden_wd=.00036/chosen,rms_hidden_wd=.008,
        auxiliary_matrix_wd=.01,vector_wd=0,selection='final 900-step validation CE, mean of seeds211/223'))
    print('FROZEN',json.dumps({'adamw_hidden':chosen,'aux':AUX,'rms_hidden':RMS}),flush=True)
    for row in old:
        if row['stage']=='confirm_steps' and (row['method']=='rms' or (row['method']=='adamw' and chosen==AUX)):
            reuse(row,'confirm_zero')
    if chosen!=AUX:
        for seed in CONFIRM:execute('adamw',seed,chosen,'confirm_zero')
    for seed in CONFIRM:
        methods=['adamw','rms'];random.Random(seed+3000).shuffle(methods)
        for method in methods:execute(method,seed,chosen if method=='adamw' else RMS,'matched_decay')
    print('COMPLETE',json.dumps({'new_formal':len(new),'training_seconds':total}),flush=True)

if __name__=='__main__':main()
