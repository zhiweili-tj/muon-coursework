"""单步换向后五个观测时点的配对散点。"""
from art import *
TEAL="#006F6E"
DATA=WORK/"results"/"one_step_followup_forks.csv"
def read():
    raw=defaultdict(dict)
    with DATA.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            k=tuple(int(r[n]) for n in ('seed','condition','fork'))
            step=int(r['step']); h=int(r['horizon'])
            assert h==step-k[2]+1 and step not in raw[k]
            ref=float(r['loss_reference']); alt=float(r['loss_branch'])
            assert ref>0 and alt>=0 and ref!=alt
            raw[k][step]=100*(ref-alt)/ref
    seeds=sorted(set(k[0] for k in raw))
    assert len(seeds)==12 and set(raw)==set(product(seeds,(1,16,64),(33,49,65)))
    # 同一对中相对第32步可能正好是第96步。读同一行即可，不增加样本数。
    pair={}
    for key,rv in sorted(raw.items()):
        steps=[key[2]+h-1 for h in (1,4,16,32)]+[96]
        assert set(steps)==set(rv)
        pair[key]=[rv[t] for t in steps]
    byseed={s:[mean(v[i] for k,v in pair.items() if k[0]==s) for i in range(5)] for s in seeds}
    q1,med,q3=([quantile(row,p) for row in zip(*byseed.values())] for p in (.25,.5,.75))
    wins=[sum(row[i]>0 for row in pair.values()) for i in range(5)]
    counts=Counter((min(r[2:4])>0,r[-1]>0) for r in pair.values())
    assert wins==[108,108,84,83,78]
    assert [round(x,2) for x in med]==[13.28,14.37,3.10,2.02,.87]
    assert counts=={(True,True):50,(True,False):14,(False,True):28,(False,False):16}
    return pair,byseed,q1,med,q3,wins,counts

pair,byseed,q1,med,q3,wins,counts=read()

def plot():
    """列为观测类别。只横移点来避免重叠，纵坐标始终是该对的真实相对差。"""
    g=Draw('fork_persistence','单步换向后两组训练损失的相对差')
    fy=lambda v:7.3+(30-v)*2.376
    for i in [-10,0,10,20,30]:
        g.line([(30,fy(i)),(445,fy(i))], '#DDE5E7' if i!=0 else '#83979F',.40 if i!=0 else .66)
        g.txt(24,fy(i)+2.8,str(i).replace('-','−')+'%',8.15,GREY,'RN','end')
    for t,label in enumerate(['换向当步','第 4 步','第 16 步','第 32 步','训练终点']):
        x=68+t*83
        values=[v[t] for v in pair.values()]
        ys=[fy(v) for v in values]
        offsets=swarm(ys,2.4)
        assert min(offsets)>-40 and max(offsets)<40
        for y,v,j in zip(ys,values,offsets):
            g.circle(x+j,y,1.03,'#218780' if v>0 else '#D86F41')
        g.txt(x,124.4,label,8.5,NAVY,'CN','middle')
        g.txt(x,137.3,f'{med[t]:.2f}%',8.55,TEAL,'RB','middle')
    g.txt(30,137.3,'中位数',8.05,GREY,'CN','end')
    g.save()

