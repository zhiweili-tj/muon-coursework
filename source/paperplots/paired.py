"""正文图 7 和补充研究图 S3。先在种子内相减，再以五个配对差估计均值和区间。"""
from art import *
from statistics import stdev

TASKS = (('mnist','手写数字','MNIST',TEAL),('fashion','服饰分类','Fashion-MNIST',RUST))
BASELINE = WORK / 'preparation/supplement_plan_20261115/figures/source_data/figS1_selected_cross_dataset'

def estimate(pairs,ref):
    assert len(pairs)==5
    vals=list(pairs.values())
    mu=mean(vals)
    h=2.7764451051977996*stdev(vals)/math.sqrt(5)
    stats=(mu,mu-h,mu+h)
    assert all(abs(a-float(b))<1e-11 for a,b in zip(stats,ref))
    return (vals,*stats)

def horizon():
    paired=rows('horizon_effects_by_seed.csv')
    summary=rows('horizon_effects_summary.csv')
    out={}
    for code,_,_,_ in TASKS:
        for key,filename in [('3600',f'image_boundary_{code}_steps_confirm.csv'),
                             ('20000',f'long_step_rates_{code}.csv'),('time',f'paired_time_rates_{code}.csv')]:
            sample=[r for r in rows(filename) if r['method']=='muon' and float(r['lr']) in (.00125,.0025)]
            group={(r['seed'],float(r['lr'])):float(r['test_ce']) for r in sample}
            pairs={r['seed']:float(r['delta_'+key]) for r in sorted(paired,key=lambda row:int(row['seed'])) if r['dataset']==code}
            assert len(sample)==len(group)==10 and all(abs(group[s,.00125]-group[s,.0025]-val)<1e-11
                                                       for s,val in pairs.items())
            if code=='fashion' and key!='time':
                assert round(mean(group[s,.00125] for s in pairs),4)=={'3600':.3131,'20000':.3337}[key]
            ref,=[r for r in summary if r['dataset']==code and r['contrast']==key]
            out[code,key]=estimate(pairs,[ref[k] for k in ('mean','lower95','upper95')])
    return out

def budget():
    def read(name):
        with (BASELINE/name).open(encoding='utf-8-sig',newline='') as f:
            return [r for r in csv.DictReader(f) if r['metric']=='test_ce' and r['comparison']=='muon_minus_adamw']
    raw=read('paired_seed_differences.csv')
    summary=read('paired_effects.csv')
    out={}
    for code,_,dataset,_ in TASKS:
        prev=None
        for key in ('steps','time'):
            selected=[r for r in raw if (r['dataset'],r['budget'])==(dataset,key)]
            pairs={r['seed']:float(r['value']) for r in selected}
            assert len(pairs)==len(selected)==5
            ref,=[r for r in summary if (r['dataset'],r['budget'])==(dataset,key)]
            out[code,key]=estimate(pairs,[ref[k] for k in ('mean','ci95_low','ci95_high')])
            if prev is not None:
                assert prev.keys()==pairs.keys()
                diff=[pairs[s]-prev[s] for s in pairs]
                assert round(mean(diff),5)=={'mnist':.00239,'fashion':-.00060}[code]
            prev=pairs
    return out

def horizon_plot():
    values=horizon()
    g=Draw('horizon_effects','测试交叉熵差（峰值 0.00125 减 0.0025）',53)
    keys=(('3600','3600 步'),('20000','20 000 步'),('time','10 秒'))
    py=lambda v:28-960*v
    # 仅连相同种子在两个定步数日程的终值，限时实验另列。
    for j,(code,zh,en,col) in enumerate(TASKS):
        base=33+213*j
        for v in [0.,-.02,-.04,-.06,-.08,-.10]:
            if j==0:grid(g,base,base+198,py(v),format(v,'.2f').replace('-','−') if v else '0',v==0)
            else:g.line([(base,py(v)),(base+198,py(v))],GRID if v else '#83979F',.40 if v else .67)
        g.txt(base+99,10,zh,8.65,NAVY,'CN','middle')
        linecolor='#A3C5C2' if not j else '#E6B4A2'
        seqs=[]
        for idx in range(5):
            seq=[]
            for k,(key,label) in enumerate(keys):
                vals,mu,a,b=values[code,key]
                seq.append((base+[24,82,151][k]+idx*4.4,py(vals[idx])))
            g.line(seq[:2],linecolor,.7)
            seqs.append(seq)
        for seq in seqs:
            for x,y in seq:
                g.circle(x,y,1.75,WHITE,col,.8)
        for i,(key,label) in enumerate(keys):
            vals,mu,a,b=values[code,key]
            x=base+[13,111,180][i]
            g.line([(x,py(a)),(x,py(b))],NAVY,1.1)
            for v in (a,b):
                g.line([(x-2.7,py(v)),(x+2.7,py(v))],NAVY,.78)
            diamond(g,x,py(mu),2.6,NAVY)
            g.txt(base+[26,96,165][i],g.h-4,label,8.3,GREY,'CN','middle')
    g.save()

def budget_plot():
    """左侧为每种预算内的配对差，右侧为同一种子下预算改变引起的差值变化。"""
    values=budget()
    with (BASELINE/'paired_seed_differences.csv').open(encoding='utf-8-sig',newline='') as f:
        raw=[r for r in csv.DictReader(f) if r['metric']=='test_ce' and r['comparison']=='muon_minus_adamw']
    def interval(scale,center,lo,hi,y,color):
        assert lo<center<hi
        g.line([(scale(lo),y),(scale(hi),y)],color,1.18)
        for bound in (lo,hi):
            g.line([(scale(bound),y-2.55),(scale(bound),y+2.55)],color,.90)
        diamond(g,scale(center),y,3.36,color)

    reference={'mnist':(.00239,-.00283,.00760),'fashion':(-.00060,-.01110,.00990)}
    for code,_,dataset,_ in TASKS:
        table={}
        for key in ('steps','time'):
            assert values[code,key][3]<0
            table[key]={r['seed']:float(r['value']) for r in raw if r['dataset']==dataset and r['budget']==key}
        assert len(table['steps'])==5 and table['steps'].keys()==table['time'].keys()
        changes=[table['time'][s]-table['steps'][s] for s in table['steps']]
        mu=mean(changes)
        half=2.7764451051977996*stdev(changes)/math.sqrt(5)
        lo,hi=mu-half,mu+half
        assert (round(mu,5),round(lo,5),round(hi,5))==reference[code] and lo<0<hi
        values[code,'change']=(changes,mu,lo,hi)

    # 两张半栏图使用相同的横轴单位长度和任务行距，供正文独立排版。
    for tag,title,origin,ticks in [
        ('a','测试交叉熵差（Muon 减 AdamW）',208,(-.03,-.02,-.01,0)),
        ('b','从等步数改为等时限后的变化',125,(-.02,-.01,0,.01,.02))]:
        g=Draw('budget_comparison-'+tag,title,height=39,width=76)
        g.txt(1,10,'S3'+tag,8.4,NAVY,'RB')
        g.txt(22,10,title,8.35,GREY)
        scale=lambda val:origin+4060*val
        g.line([(1,55.5),(g.w-2,55.5)],'#E1E9E9',.47)
        for t in ticks:
            x=scale(t)
            g.line([(x,18.5),(x,92.5)],GRID if t else '#778F9A',.43 if t else .82)
            label=f'{t:.2f}'.replace('-','−') if t else '0'
            g.txt(x,105.6,label,8.15,GREY,'RN','middle')
        for j,(code,zh,dataset,color) in enumerate(TASKS):
            mid=35.5+40*j
            g.txt(1,mid+2.85,zh,8.35,NAVY)
            groups=(('steps','3600 步',mid-8),('time','10 秒',mid+8)) if tag=='a' else (('change','',mid),)
            for key,label,y in groups:
                if label:g.txt(73,y+2.8,label,8.15,GREY,'CN','end')
                _,mu,lo,hi=values[code,key]
                interval(scale,mu,lo,hi,y,color)
        g.save()

if __name__=='__main__':
    horizon_plot()
    budget_plot()
