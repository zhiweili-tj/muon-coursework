"""Two-task CPU optimizer study. See ../protocol.md before running.
Muon formulas adapted from https://github.com/KellerJordan/Muon (MIT).
"""
import argparse, csv, json, math, os, platform, random, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import sklearn

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
DEV = [11,23]
CONFIRM = [101,103,107,109,113]
SETTINGS = {
 'text':dict(steps=300,batch=16,length=64,eval_interval=50,threshold=2.8,
             adam_lrs=[.001,.003,.009],muon_lrs=[.01,.03,.09],rms_lrs=[.005,.015,.045],
             methods=['adamw','keller','rms']),
 'digits':dict(steps=180,batch=64,eval_interval=30,threshold=.95,
               adam_lrs=[.001,.003,.01],muon_lrs=[.01,.03,.09],rms_lrs=[.005,.015,.045],
               methods=['adamw','rms'])}

def dump_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def dump_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def ns5(g):
    x=g.float();transposed=x.shape[0]>x.shape[1]
    if transposed:x=x.T
    x=x/(x.norm()+1e-7)
    for _ in range(5):
        a=x@x.T
        x=3.4445*x+(-4.7750*a+2.0315*a@a)@x
    return x.T if transposed else x

def scale(shape,method):
    m,n=shape
    return max(1,m/n)**.5 if method=='keller' else .2*max(m,n)**.5

class Muon(torch.optim.Optimizer):
    def __init__(self,params,lr,method,weight_decay):
        self.method=method
        super().__init__(params,dict(lr=lr,weight_decay=weight_decay))
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:continue
                state=self.state[p]
                if not state:state['momentum']=torch.zeros_like(p)
                state['momentum'].lerp_(p.grad,.05)
                update=ns5(p.grad.lerp(state['momentum'],.95))*scale(p.shape,self.method)
                p.mul_(1-group['lr']*group['weight_decay'])
                p.add_(update,alpha=-group['lr'])

class Block(nn.Module):
    def __init__(self):
        super().__init__();d=32
        self.n1=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d,bias=False)
        self.proj=nn.Linear(d,d,bias=False);self.n2=nn.LayerNorm(d)
        self.fc1=nn.Linear(d,4*d,bias=False);self.fc2=nn.Linear(4*d,d,bias=False)
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=[y.view(b,t,4,8).transpose(1,2) for y in self.qkv(self.n1(x)).chunk(3,-1)]
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.proj(a.transpose(1,2).contiguous().view(b,t,d))
        return x+self.fc2(F.gelu(self.fc1(self.n2(x))))

class TextModel(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.embed=nn.Embedding(vocab,32);self.pos=nn.Embedding(64,32)
        self.blocks=nn.ModuleList([Block(),Block()]);self.norm=nn.LayerNorm(32)
        self.head=nn.Linear(32,vocab,bias=False)
    def forward(self,x):
        x=self.embed(x)+self.pos(torch.arange(x.shape[1]))
        for block in self.blocks:x=block(x)
        return self.head(self.norm(x))

class DigitModel(nn.Module):
    def __init__(self):
        super().__init__();self.hidden1=nn.Linear(64,64);self.hidden2=nn.Linear(64,32)
        self.head=nn.Linear(32,10)
    def forward(self,x):return self.head(F.gelu(self.hidden2(F.gelu(self.hidden1(x)))))

def is_hidden(name,p):
    return p.ndim==2 and (name.startswith('blocks.') or name.startswith('hidden'))

def optimizers(model,method,aux_lr,matrix_lr,decay=False):
    matrices,aux_matrices,scalars=[],[],[]
    for name,p in model.named_parameters():
        if method!='adamw' and is_hidden(name,p):matrices.append(p)
        elif p.ndim>=2:aux_matrices.append(p)
        else:scalars.append(p)
    adam=torch.optim.AdamW([dict(params=aux_matrices,weight_decay=.01 if decay else 0),
                           dict(params=scalars,weight_decay=0)],lr=aux_lr,
                          betas=(.9,.95),eps=1e-8,foreach=False)
    opts=[adam]
    if matrices:
        opts.append(Muon(matrices,matrix_lr,method,.01*aux_lr/matrix_lr if decay else 0))
    for opt in opts:
        for group in opt.param_groups:group['initial_lr']=group['lr']
    return opts

def state_bytes(opts):
    return sum(value.numel()*value.element_size() for opt in opts
               for state in opt.state.values() for value in state.values()
               if torch.is_tensor(value))

def load_data():
    raw=(ROOT/'data/tinyshakespeare.txt').read_text(encoding='utf-8')
    n=len(raw);bounds=[0,int(.9*n),int(.95*n),n]
    parts=[raw[bounds[i]:bounds[i+1]] for i in range(3)]
    vocabulary=sorted(set(parts[0]));lookup={c:i for i,c in enumerate(vocabulary)}
    unknown=len(vocabulary)
    tokens=[torch.tensor([lookup.get(c,unknown) for c in part]) for part in parts]
    def windows(x):
        starts=torch.linspace(0,len(x)-65,256).long()
        ix=starts[:,None]+torch.arange(65)
        all_tokens=x[ix]
        return all_tokens[:,:-1],all_tokens[:,1:]
    text=dict(train=tokens[0],validation=windows(tokens[1]),test=windows(tokens[2]),
              vocab=unknown+1)
    digits=load_digits();indices=np.arange(len(digits.target))
    trv,te=train_test_split(indices,test_size=.2,random_state=20261029,stratify=digits.target)
    tr,va=train_test_split(trv,test_size=.25,random_state=20261029,stratify=digits.target[trv])
    x=torch.tensor(digits.data,dtype=torch.float32)/16
    y=torch.tensor(digits.target,dtype=torch.long)
    digit=dict(train=(x[tr],y[tr]),validation=(x[va],y[va]),test=(x[te],y[te]))
    provenance=dict(text=dict(source='https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
       characters=n,bounds=bounds,training_characters=len(vocabulary),vocab_with_unk=unknown+1,
       unknown_counts=[sum(c not in lookup for c in p) for p in parts],
       eval_windows=256,eval_targets_per_split=256*64),
       digits=dict(source='sklearn.datasets.load_digits / UCI Optical Recognition of Handwritten Digits',
       sklearn=sklearn.__version__,n=len(indices),sizes=[len(tr),len(va),len(te)],
       split_seed=20261029,normalization='fixed pixel range division by 16'))
    dump_json(ROOT/'data/provenance.json',provenance)
    np.savez(ROOT/'data/digits_split_indices.npz',train=tr,validation=va,test=te)
    dump_json(ROOT/'data/text_vocab.json',dict(characters=vocabulary,unknown_index=unknown))
    return dict(text=text,digits=digit)

def model_for(task,data):return TextModel(data['vocab']) if task=='text' else DigitModel()

def batch_for(task,data,generator):
    batch=SETTINGS[task]['batch']
    if task=='text':
        starts=torch.randint(len(data['train'])-64,(batch,),generator=generator)
        tokens=data['train'][starts[:,None]+torch.arange(65)]
        return tokens[:,:-1],tokens[:,1:]
    x,y=data['train'];ix=torch.randint(len(x),(batch,),generator=generator)
    return x[ix],y[ix]

@torch.no_grad()
def evaluate(model,pair):
    model.eval();total=0;loss=0.;correct=0
    for start in range(0,len(pair[0]),64):
        x,y=pair[0][start:start+64],pair[1][start:start+64]
        z=model(x);loss+=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten(),reduction='sum').item()
        correct+=(z.argmax(-1)==y).sum().item();total+=y.numel()
    return dict(ce=loss/total,accuracy=correct/total,ppl=math.exp(loss/total))

def trial(task,method,seed,aux_lr,matrix_lr,data,stage,smoke=False):
    cfg=SETTINGS[task];steps=30 if smoke else cfg['steps']
    torch.manual_seed(seed);model=model_for(task,data);opts=optimizers(model,method,aux_lr,matrix_lr,stage=='decay')
    generator=torch.Generator().manual_seed(seed+100000)
    identifier=f'{task}_{stage}_{method}_s{seed}_a{aux_lr:g}_m{matrix_lr:g}'
    train_seconds=0.;update_seconds=0.;threshold_step=None;threshold_time=None;hist=[]
    tick=time.perf_counter();last=evaluate(model,data['validation'])
    hist.append(dict(run_id=identifier,task=task,stage=stage,method=method,seed=seed,step=0,units=0,
                     train_seconds=0,val_ce=last['ce'],val_accuracy=last['accuracy']))
    for step in range(1,steps+1):
        started=time.perf_counter();model.train();x,y=batch_for(task,data,generator)
        model.zero_grad(set_to_none=True);z=model(x)
        loss=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten())
        if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss: {identifier} step {step}')
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
        warmup=int(cfg['steps']*.1)
        factor=step/warmup if step<=warmup else .1+.9*.5*(1+math.cos(math.pi*(step-warmup)/(cfg['steps']-warmup)))
        for opt in opts:
            for group in opt.param_groups:group['lr']=group['initial_lr']*factor
        opt_tick=time.perf_counter()
        for opt in opts:opt.step()
        update_seconds+=time.perf_counter()-opt_tick;train_seconds+=time.perf_counter()-started
        if step%cfg['eval_interval']==0 or step==steps:
            last=evaluate(model,data['validation'])
            reached=last['ce']<=cfg['threshold'] if task=='text' else last['accuracy']>=cfg['threshold']
            if threshold_step is None and reached:threshold_step=step;threshold_time=train_seconds
            hist.append(dict(run_id=identifier,task=task,stage=stage,method=method,seed=seed,step=step,
                units=step*cfg['batch']*(64 if task=='text' else 1),train_seconds=train_seconds,
                val_ce=last['ce'],val_accuracy=last['accuracy']))
    duration=time.perf_counter()-tick
    row=dict(run_id=identifier,task=task,stage=stage,method=method,seed=seed,aux_lr=aux_lr,
             matrix_lr=matrix_lr,steps=steps,units=steps*cfg['batch']*(64 if task=='text' else 1),
             val_ce=last['ce'],val_accuracy=last['accuracy'],train_seconds=train_seconds,
             optimizer_seconds=update_seconds,elapsed_including_validation=duration,
             state_tensor_bytes=state_bytes(opts),parameter_count=sum(p.numel() for p in model.parameters()),
             threshold_step=threshold_step,threshold_train_seconds=threshold_time,
             matrix_weight_decay=(.01 if method=='adamw' else .01*aux_lr/matrix_lr) if stage=='decay' else 0,
             auxiliary_matrix_decay=.01 if stage=='decay' else 0)
    if stage in ['confirm','decay']:
        test=evaluate(model,data['test'])
        row.update({'test_'+k:v for k,v in test.items()})
    print(json.dumps(row),flush=True)
    return row,hist

def mapping_check():
    # Digits hidden matrices have n=64, so c_RMS/c_Keller=.2 sqrt(64)=1.6.
    torch.manual_seed(99);maximum=0.
    for shape in [(64,64),(32,64)]:
        a=nn.Parameter(torch.randn(shape));b=nn.Parameter(a.detach().clone())
        oa=Muon([a],.02,'keller',0);ob=Muon([b],.02/1.6,'rms',0)
        for _ in range(8):
            grad=torch.randn_like(a);a.grad=grad.clone();b.grad=grad.clone();oa.step();ob.step()
            maximum=max(maximum,(a-b).abs().max().item())
    assert maximum<2e-6,maximum
    # Verify both shape formulas and demonstrate the text fc2 relative scale changes.
    ratios={str(shape):scale(shape,'rms')/scale(shape,'keller') for shape in [(96,32),(32,32),(128,32),(32,128)]}
    for shape in [(96,32),(32,32),(128,32),(32,128)]:
        assert abs(scale(shape,'rms')/scale(shape,'keller')-.2*shape[1]**.5)<1e-10
    result=dict(digits_eight_step_max_abs_difference=maximum,text_shape_scaling_ratios=ratios)
    dump_json(RESULTS/'scaling_equivalence_check.json',result)
    print('SCALING_CHECK',json.dumps(result),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);data=load_data();mapping_check()
    metadata=dict(settings=SETTINGS,development_seeds=DEV,confirmation_seeds=CONFIRM,
        python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
        cpu=platform.processor(),logical_cpus=os.cpu_count(),torch_threads=2,interop_threads=1,
        budget_training_seconds=1200,budget_training_calls=90)
    dump_json(RESULTS/'metadata.json',metadata)
    if args.smoke:
        rows=[]
        for task in ['text','digits']:
            for method in ['adamw','rms']:
                row,_=trial(task,method,999,.003,.015 if method!='adamw' else .003,data[task],'smoke',True)
                rows.append(row)
        dump_csv(RESULTS/'smoke.csv',rows);return
    rows=[];curves=[];selected={};selections=[]
    smoke=list(csv.DictReader((RESULTS/'smoke.csv').open(encoding='utf-8')))
    cumulative=sum(float(x['train_seconds']) for x in smoke)
    estimates={task:max(float(x['train_seconds'])*SETTINGS[task]['steps']/30 for x in smoke if x['task']==task) for task in SETTINGS}
    budget=dict(smoke_calls=len(smoke),formal_calls=0,training_seconds=cumulative)
    def execute(task,method,seed,aux_lr,matrix_lr,stage):
        nonlocal cumulative
        if len(rows)+len(smoke)>=90:raise RuntimeError('Training-call limit reached')
        if cumulative+1.3*estimates[task]>1200:raise RuntimeError('Training budget would be exceeded before '+task+' '+stage)
        try:row,history=trial(task,method,seed,aux_lr,matrix_lr,data[task],stage)
        except Exception:
            with (RESULTS/'failures.log').open('a',encoding='utf-8') as f:
                f.write(f'\n{task},{method},{seed},{aux_lr},{matrix_lr},{stage}\n'+traceback.format_exc())
            raise
        cumulative+=row['train_seconds'];rows.append(row);curves.extend(history)
        estimates[task]=max(estimates[task],row['train_seconds'])
        budget.update(formal_calls=len(rows),training_seconds=cumulative)
        dump_csv(RESULTS/'runs.csv',rows);dump_csv(RESULTS/'learning_curves.csv',curves)
        dump_json(RESULTS/'budget.json',budget)
    for task in ['text','digits']:
        cfg=SETTINGS[task];selected[task]={}
        jobs=[(seed,lr) for seed in DEV for lr in cfg['adam_lrs']]
        random.Random(20261029).shuffle(jobs)
        for seed,lr in jobs:execute(task,'adamw',seed,lr,lr,'development')
        candidates=[]
        for lr in cfg['adam_lrs']:
            vals=[r['val_ce'] for r in rows if r['task']==task and r['method']=='adamw' and r['aux_lr']==lr]
            candidates.append((np.mean(vals),lr));selections.append(dict(task=task,method='adamw',aux_lr=lr,matrix_lr=lr,val_ce_mean=np.mean(vals),n=len(vals)))
        aux_lr=min(candidates)[1];selected[task]['adamw']=dict(aux_lr=aux_lr,matrix_lr=aux_lr)
        jobs=[]
        for seed in DEV:
            group=[(method,lr) for method in cfg['methods'] if method!='adamw'
                   for lr in cfg['muon_lrs' if method=='keller' else 'rms_lrs']]
            random.Random(20261029+seed).shuffle(group)
            jobs.extend((seed,method,lr) for method,lr in group)
        for seed,method,lr in jobs:execute(task,method,seed,aux_lr,lr,'development')
        for method in cfg['methods']:
            if method=='adamw':continue
            candidates=[]
            for lr in cfg['muon_lrs' if method=='keller' else 'rms_lrs']:
                vals=[r['val_ce'] for r in rows if r['task']==task and r['method']==method and r['matrix_lr']==lr]
                candidates.append((np.mean(vals),lr));selections.append(dict(task=task,method=method,aux_lr=aux_lr,matrix_lr=lr,val_ce_mean=np.mean(vals),n=len(vals)))
            selected[task][method]=dict(aux_lr=aux_lr,matrix_lr=min(candidates)[1])
        dump_json(RESULTS/'frozen_configs.json',selected);dump_csv(RESULTS/'validation_selection.csv',selections)
        for seed in CONFIRM:
            methods=cfg['methods'].copy();random.Random(1000+seed).shuffle(methods)
            for method in methods:execute(task,method,seed,**selected[task][method],stage='confirm')
    # Optional prespecified matched-shrinkage block comes after all primary confirmations.
    projected=10*estimates['text']+10*estimates['digits']
    if cumulative+1.2*projected<1200:
        for task in ['text','digits']:
            for seed in CONFIRM:
                methods=['adamw','rms'];random.Random(2000+seed).shuffle(methods)
                for method in methods:execute(task,method,seed,**selected[task][method],stage='decay')
    else:
        budget['decay_block_omitted']='remaining conservative projection exceeds 1200 training seconds'
    dump_json(RESULTS/'budget.json',budget)
    print('COMPLETE',json.dumps(budget),flush=True)

if __name__=='__main__':main()
