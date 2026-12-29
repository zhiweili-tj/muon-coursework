"""正文图 4 和 6。只读取已存结果，重新配对、核对汇总并渲染。"""
from art import *
from statistics import median

CONDS = (1, 16, 64)
RATES = (.03, .1, .3)
SEEDS = tuple(range(392001,392013))
KEYS = set(product(CONDS, SEEDS))

def grouped_steps(filename,first):
    d=defaultdict(dict)
    for r in rows(filename):
        k=int(r['condition']),int(r['seed'])
        step=int(r['step'])
        assert step not in d[k] and float(r['rate'])==.1
        d[k][step]=r
    assert set(d)==KEYS and all(set(v)==set(range(first,97)) for v in d.values())
    return d

def get_trials():
    t=grouped_steps('momentum_trials.csv',2)
    mom=grouped_steps('direction_linesearch_steps.csv',2)
    rev=grouped_steps('reverse_path_steps.csv',33)
    one={(int(r['condition']),int(r['seed'])):r for r in rows('direction_linesearch_seeds.csv')}
    two={(int(r['condition']),int(r['seed'])):r for r in rows('reverse_path_seeds.csv')}
    assert set(one)==set(two)==KEYS
    paired={}
    for key in sorted(KEYS):
        wins={i: int(float(r['loss_momentum']) < float(r['loss_batch'])) for i,r in t[key].items()}
        assert all(wins[i]==int(r['momentum_better']) for i,r in t[key].items())
        early,late=(sum(wins[i] for i in indices) for indices in (range(2,33),range(33,97)))
        assert early==int(one[key]['early_wins']) and late==int(one[key]['late_wins'])
        def relative(data):
            r=(data[key][i] for i in range(33,97))
            return mean((float(x['momentum_best_loss'])-float(x['batch_best_loss']))/
                        float(x['loss_at_shrunken_weights']) for x in r)
        m,b=relative(mom),relative(rev)
        assert math.isclose(m,float(one[key]['late_mean_relative_loss_gap']),abs_tol=1e-12)
        assert math.isclose(b,float(two[key]['relative_excess_mean']),abs_tol=1e-12)
        paired[key]=(100*early/31,100*late/64,100*m,100*b)
    assert [round(sum(x)*n/100) for x,n in zip(zip(*paired.values()),(31,64))]==[264,4]
    assert [round(mean(v),2) for v in list(zip(*paired.values()))[2:]]==[19.09,2.97]
    return paired

def trials():
    """左图逐次显示实际试走的结果，右图按条件汇总各自最优步长的配对差。"""
    data=get_trials()
    raw=grouped_steps('momentum_trials.csv',2)
    winners=[]
    for (condition,seed),ts in sorted(raw.items()):
        for t,r in ts.items():
            m=float(r['loss_momentum']);b=float(r['loss_batch'])
            assert m!=b
            if m<b:winners.append((condition,seed,t))
    assert len(winners)==268
    assert sum(2<=t<=8 for _,_,t in winners)==190
    assert not any(17<=t<=32 for _,_,t in winners)
    assert sorted(t for c,s,t in winners if t>32)==[46,84,87,95]
    def swatch(x,y,c,txt):
        g.rect(x,y-5.9,7.1,5.5,c)
        g.txt(x+10.5,y,txt,8.15,GREY)
    # 两个独立的小图，色块图与条形图共用三个条件数的行中心。
    g=Draw('momentum_trials-a','各训练步等长试走的结果',46.5,86)
    panel(g,1,10,'a','等长试走时损失较低的方向')
    start=29.;left=28.;dx=2.21;dy=2.06;stride=29.4
    swatch(left,22.4,TEAL,'动量方向')
    swatch(left+65,22.4,'#DFE9EB','当前批次方向')
    for i,c in enumerate(CONDS):
        y=start+i*stride
        g.txt(23,y+6*dy+2.6,f'κ = {c}',8.05,GREY,'RN','end')
        g.rect(left,y,dx*95,12*dy,'#EAF0F2')
        for k in [8,16,32,48,64,80]:
            x=left+dx*(k-1)
            g.line([(x,y),(x,y+12*dy)],'#CBDADD' if k<=32 else '#D8E4E7',.39)
        for l in range(1,12):
            g.line([(left,y+l*dy),(left+dx*95,y+l*dy)],WHITE,.17)
    for c,s,t in winners:
        g.rect(left+dx*(t-2)+.055,start+stride*CONDS.index(c)+dy*SEEDS.index(s)+.07,dx-.11,dy-.14,TEAL)
    for t in (2,8,16,32,48,64,80,96):
        g.txt(left+dx*(t-1.5),124.3,str(t),8.15,GREY,'RN','middle')
    g.save()
    g=Draw('momentum_trials-b','各取最佳步长后的平均相对损失差',46.5,66)
    panel(g,1,10,'b','各取最佳步长后的平均损失差')
    swatch(25,22.4,TEAL,'动量轨迹')
    swatch(91,22.4,RUST,'零动量轨迹')
    xbase=28.;unit=5.91
    for v in (0,5,10,15,20,25):
        x=xbase+v*unit
        g.line([(x,start),(x,start+stride*2+12*dy)],GRID if v else '#90A9AC',.43 if v else .65)
        g.txt(x,124.3,f'{v}%',8.1,GREY,'RN','middle')
    for i,c in enumerate(CONDS):
        mid=start+i*stride+6*dy
        g.txt(23,mid+2.6,f'κ = {c}',8.05,GREY,'RN','end')
        for j,col in enumerate([TEAL,RUST]):
            v=mean(data[c,s][2+j] for s in SEEDS)
            cy=mid-4.7+9.4*j
            g.rect(xbase,cy-2.85,unit*v,5.7,col)
            g.txt(xbase+unit*v+3.3,cy+2.75,f'{v:.1f}%',8.1,GREY,'RN')
    g.save()

def endpoints():
    """每个条件数单独成图。折线平均绝对风险，末行对每对的比值取中位数。"""
    raw=rows('momentum_endpoints.csv')
    data={(int(r['condition']),float(r['rate']),int(r['seed'])):
          (float(r['risk_momentum']),float(r['risk_batch'])) for r in raw}
    conds=(1,16,64);rates=(.03,.1,.3);seeds=range(392001,392013)
    assert len(data)==len(raw)==108 and data.keys()==set(product(conds,rates,seeds))
    for r in raw:
        assert math.isclose(float(r['risk_momentum'])/float(r['risk_batch']),float(r['paired_ratio']),rel_tol=1e-12)
    assert all(data[c,.03,s][j]>data[c,.1,s][j] for c,s,j in product(conds,seeds,range(2)))
    totals=[[mean(data[c,h,s][j] for s in seeds for c in conds) for h in rates] for j in range(2)]
    assert [[round(t[0],5),round(t[1],5)] for t in totals]==[[.04059,.00118],[.05159,.00016]]
    for i,c in enumerate(conds):
        mu=[[mean(data[c,h,s][j] for s in seeds) for h in rates] for j in (0,1)]
        ratios=[[data[c,h,s][0]/data[c,h,s][1] for s in seeds] for h in rates]
        mids=[median(v) for v in ratios]
        assert tuple(round(v,2) for v in mids)==[(.56,7.70,2.91),(.86,6.38,2.71),(.91,6.85,2.44)][i]
        assert [sum(v<1 for v in t) for t in ratios]==[[12,0,0],[10,0,0],[8,0,0]][i]
        g=Draw(f'momentum_endpoints-k{c}',f'条件数 {c} 时第 96 步的平均超额风险与配对风险比',height=46,width=(57.3 if i==0 else 46.8))
        margin=32.76 if i==0 else 3.0
        g.txt(margin+64.2,9.5,f'条件数 {c}',8.65,NAVY,'CN','middle')
        x=lambda rate:margin+10.1+109.0*math.log10(rate/.03)
        y=lambda v:94-24.6*math.log10(v/.0001)
        for v in [.1,.01,.001,.0001]:
            if i==0:grid(g,margin,margin+127,y(v),f'{v:g}')
            else:g.line([(margin,y(v)),(margin+127,y(v))],'#DBE4E5',.4)
        for j,(col,dash) in enumerate(((TEAL,()),(RUST,(3.45,2.15)))):
            pts=[(x(h),y(t)) for h,t in zip(rates,mu[j])]
            g.line(pts,col,1.18,dash)
            # 第一档两个均值接近，用短横刻度保留二者高度，避免圆点互相遮挡。
            g.line([(pts[0][0]-3.1,pts[0][1]),pts[0]],col,.86)
            for xx,yy in pts[1:]:
                if j==0:g.circle(xx,yy,1.93,col,WHITE,.40)
                else:diamond(g,xx,yy,2.4,WHITE,col,.86)
        if i==0:
            for j,(col,label,dash) in enumerate(((TEAL,'β = 0.95',()),(RUST,'β = 0',(3.45,2.15)))):
                ly=29.1+j*10.5
                g.line([(100,ly),(115,ly)],col,1.06,dash)
                if j==0:g.circle(107.5,ly,1.64,col,WHITE,.33)
                else:diamond(g,107.5,ly,1.97,WHITE,col,.75)
                g.txt(119,ly+2.7,label,8.1,GREY,'RN')
        for yy,s in [(106.8,'峰值'),(123,'风险比')]:
            if not i:g.txt(27.9,yy,s,8.05,GREY,'CN','end')
        g.line([(margin,112),(margin+127,112)],GRID,.4)
        for h,v in zip(rates,mids):
            g.txt(x(h),106.8,f'{h:g}',8.1,GREY,'RN','middle')
            g.txt(x(h),124,f'{v:.2f}',8.65,TEAL if v<1 else RUST,'RB','middle')
        g.save()


if __name__=='__main__':
    trials()
    endpoints()
