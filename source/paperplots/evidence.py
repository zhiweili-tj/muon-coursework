"""正文图 3、8。按论文实验记录逐点计算，训练轨迹保留原有采样位置。"""
from art import *
from statistics import stdev

def band(g,x,low,high,col):
    coords=list(zip(x,low))+list(reversed(list(zip(x,high))))
    g.path([('M',*coords[0])]+[('L',*p) for p in coords[1:]]+[('Z',)],col)

def reg():
    rr=rows('regression_directions.csv')
    er=rows('regression_exact_polar.csv')
    key=lambda r:tuple(int(r[f]) for f in ['condition','seed','step'])
    q={key(r):[float(r[f]) for f in ['error_to_gradient','error_to_momentum']] for r in rr}
    p={key(r):float(r['exact_polar_distance']) for r in er}
    seeds=sorted(set(s for c,s,t in q));steps=range(1,97)
    assert len(rr)==len(er)==len(p)==len(q)==3456 and len(seeds)==12
    assert set(q)==set(p)==set(product([1,16,64],seeds,steps))
    assert all(0<=p[k]<=2+1e-10 and abs(a-b)<=p[k]+1e-9 for k,(a,b) in q.items())
    g=Draw('regression_directions','实际更新与两个极因子的距离，以及极因子间的距离分布',49.8)
    panel(g,2,10,'a','实际方向与极因子的距离')
    panel(g,242,10,'b','距离达到阈值的位置占比')
    x=lambda t:18+(t-1)*198/95
    y=lambda v:111-v*39.5
    for v in [0,1,2]: grid(g,18,216,y(v),str(v),v==0)
    for t in [1,24,48,72,96]:g.txt(x(t),123,t,8.2,GREY,'RN','middle')
    g.txt(117,137,'更新步数',8.2,GREY,'CN','middle')
    for j,color,tint,pattern in [(0,RUST,'#FAE2D6',()),(1,TEAL,'#C5E5DF',(3,2))]:
        samples=[[q[64,s,t][j] for s in seeds] for t in steps]
        lo,mid,hi=([y(quantile(v,level)) for v in samples] for level in [.25,.5,.75])
        xx=[x(t) for t in steps]
        band(g,xx,lo,hi,tint)
        g.line(list(zip(xx,mid)),color,1.25,pattern)
    g.txt(111,27,'完整梯度',8.35,RUST,'CN','middle')
    g.txt(111,91,'动量',8.35,TEAL,'CN','middle')
    xx=lambda u:271+84*u
    yy=lambda v:111-88*v
    for k in [0,25,50,75,100]:grid(g,271,439,yy(k/100),str(k)+'%',k==0)
    for v in [0,.5,1,1.5,2]:g.txt(xx(v),123,str(v),8.2,GREY,'RN','middle')
    g.txt(355,137,'两极因子的距离阈值',8.2,GREY,'CN','middle')
    # 经验生存函数，跳点取左极限。
    n=len(p);remaining=n;step=[(xx(0),yy(1))]
    for val,ct in sorted(Counter(p.values()).items()):
        step.append((xx(val),yy(remaining/n)))
        remaining-=ct
        step.append((xx(val),yy(remaining/n)))
    step.append((xx(2),yy(0)))
    hits=sum(d>=1 for d in p.values());assert hits==3306
    rate=hits/n
    g.line([(xx(1),yy(0)),(xx(1),yy(rate))],MUTED,.62,(2,2))
    g.line(step,RUST,1.36)
    g.circle(xx(1),yy(rate),2.45,RUST,WHITE,.68)
    g.txt(xx(1)+6,yy(rate)+13,f'{rate:.1%}',9.2,RUST,'RB')
    g.save()

def fashion():
    def load(file):
        raw=rows(file)
        vals={(int(r['seed']),int(r['schedule_steps']),float(r['lr']),int(r['step'])):float(r['validation_ce']) for r in raw}
        assert len(vals)==len(raw)
        return vals
    a=load('fashion_schedule_trajectory.csv')
    b=load('fashion_schedule_confirm_runs.csv')
    seeds=range(412201,412206);new=range(621201,621207)
    ts=[0,1000,2000,3600,6000,10000,15000,20000]
    horizons=[3600,20000];rates=[0.00125,0.0025]
    assert set(a)==set(product(seeds,horizons,rates,ts))
    assert set(b)==set(product(new,horizons,rates,[20000]))
    g=Draw('fashion_schedule_paths','服饰分类的验证交叉熵：峰值间的差异和改变日程造成的增量',54)
    panel(g,2,10,'a','小峰值与大峰值的损失差')
    panel(g,275,10,'b','改用长日程后的损失增量')
    x=lambda t:30+t*213/20000
    y=lambda v:71-475*v
    for v in [-.1,-.05,0,.05,.1]:
        grid(g,30,243,y(v),f'{v:.2f}'.replace('-','−') if v else '0',v==0)
    for t in [0,2000,3600,10000,15000,20000]:
        g.txt(x(t),132,f'{t/1000:g}',8.15,GREY,'RN','middle')
    g.txt(137,147,'更新步数（千步）',8.2,GREY,'CN','middle')
    g.line([(x(3600),y(.1)),(x(3600),y(-.1))],'#9DAFB5',.55,(2,2))
    vals=[]
    for h,col,tint in zip(horizons,[TEAL,RUST],['#D3EBE7','#FBE3D6']):
        vec=[[a[s,h,rates[0],t]-a[s,h,rates[1],t] for s in seeds] for t in ts]
        m=[mean(v) for v in vec]; e=[2.776445105197799*stdev(v)/math.sqrt(5) for v in vec]
        xx=[x(t) for t in ts]
        if h == 20000:
            for step, target in ((2000, .00561), (3600, -.02351), (20000, -.08747)):
                idx=ts.index(step)
                assert round(m[idx],5) == target
                assert all(u*target > 0 for u in vec[idx])
        vals.append(m)
        band(g,xx,[y(u-v) for u,v in zip(m,e)],[y(u+v) for u,v in zip(m,e)],tint)
    assert [round(m[3],4) for m in vals]==[.0012,-.0235]
    for j,col in enumerate([TEAL,RUST]):
        pts=list(zip(xx,[y(v) for v in vals[j]]))
        g.line(pts,col,1.32,(4,2.3) if j else ())
        for u,v in pts:
            if j:diamond(g,u,v,2.3,WHITE,col,.98)
            else:g.circle(u,v,1.86,WHITE,col,.93)
    g.txt(203,79,'短日程',8.2,TEAL)
    g.txt(128,106,'长日程',8.2,RUST)
    # 两个峰值各自在同一训练步数下取长日程减短日程，再在新种子内部配对。
    changes=[[b[s,20000,lr,20000]-b[s,3600,lr,20000] for lr in rates] for s in new]
    d=[large-small for small,large in changes]
    ci=2.570581835636305*stdev(d)/math.sqrt(6)
    assert [round(v,5) for v in (mean(d),mean(d)-ci,mean(d)+ci)]==[.04192,.035,.04885]
    assert min(d)>0
    mu=[mean(col) for col in zip(*changes)]
    assert [round(v,5) for v in mu]==[.02669,.06861]
    py=lambda v:118.5-950*v
    for j in range(6):grid(g,292,445,py(j*.02),f'{j*.02:.2f}' if j else '0',j==0)
    xa,xb=329,406
    for i,(s,l) in enumerate(changes):
        off=(i-2.5)*3.65
        g.line([(xa+off,py(s)),(xb+off,py(l))],'#99B4B6',.74)
    for i,(s,l) in enumerate(changes):
        off=(i-2.5)*3.65
        for u,v in [(xa+off,py(s)),(xb+off,py(l))]:g.circle(u,v,1.6,WHITE,'#71989B',.77)
    g.line([(xa,py(mu[0])),(xb,py(mu[1]))],NAVY,1.5)
    for i,(u,v,label) in enumerate(zip([xa,xb],mu,['小峰值','大峰值'])):
        g.circle(u,py(v),2.55,NAVY,WHITE,.63)
        g.txt(u,py(v)+(19 if i==0 else -21),f'+{v:.4f}',8.55,NAVY,'RB','middle')
        g.txt(u,132,label,8.2,GREY,'CN','middle')
    g.save()
if __name__=='__main__':reg();fashion()
