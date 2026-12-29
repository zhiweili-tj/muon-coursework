"""从配对观测重绘换基实验与检查时机实验。"""
from statistics import stdev
from art import *

def ribbon(g,xs,lows,highs,color):
    pts=list(zip(xs,lows))+list(zip(xs,highs))[::-1]
    g.c.saveState()
    g.c.setFillAlpha(.72)
    g.svg.append('<g opacity="0.72">')
    g.path([('M',*pts[0])]+[('L',*p) for p in pts[1:]]+[('Z',)],color)
    g.svg.append('</g>')
    g.c.restoreState()

def mark(g,kind,x,y,r,color,filled=True,lw=.65):
    inner=color if filled else WHITE
    if kind=='circle':
        g.circle(x,y,r,inner,color,lw)
    elif kind=='diamond':
        diamond(g,x,y,r*1.2,inner,color,lw)
    else:
        g.path([('M',x-r,y-r),('L',x+r,y-r),('L',x+r,y+r),('L',x-r,y+r),('Z',)],inner,color,lw)

def key(g,x,y,title,style):
    kind,color,dash,fill=style
    g.line([(x,y),(x+14,y)],color,1.1,dash)
    mark(g,kind,x+7,y,1.55,color,fill,.8)
    g.txt(x+19,y+2.9,title,8.2,GREY,'RN' if title.isascii() else 'CN')

def rotation():
    path=WORK/'拓展实验_矩阵与预算'/'rotation'/'endpoints.csv'
    raw=rows(path)
    obs={(r['method'],int(r['condition']),int(r['angle']),int(r['seed'])):r for r in raw}
    angles=[0,15,30,45,60,90]
    seeds=range(392001,392013)
    methods=['AdamW','Muon']
    conditions=[1,16,64]
    assert len(obs)==len(raw) and set(obs)==set(product(methods,conditions,[-1]+angles,seeds))
    for r in raw:
        assert math.isclose(float(r['final_ratio']),float(r['transformed_risk'])/float(r['base_risk']),rel_tol=1e-11)
    def values(method,c,a,metric):
        return [float(obs[method,c,a,s][metric]) for s in seeds]
    def quartile(v):
        return [quantile(v,p) for p in [.25,.5,.75]]
    assert [round(z,2) for z in quartile(values('AdamW',64,90,'final_ratio'))]==[8.19,9.85,13.02]
    assert round(100*quantile(values('AdamW',64,90,'path_error'),.5),1)==36.6
    assert round(quantile(values('AdamW',1,90,'final_ratio'),.5),2)==.99
    # 轨迹偏移与风险比各自出图，供论文内独立排版。
    g=Draw('rotation-a','换基后的相对轨迹偏移',39,76)
    g.txt(1,10,'S2a',8.4,NAVY,'RB')
    g.txt(22,10,'相对轨迹偏移',8.35,GREY)
    x1=lambda a:58+a*(147/90)
    y1=lambda t:93-1.78*t
    for i in [0,10,20,30,40]:
        grid(g,24,209,y1(i),f'{i}%',i==0)
    g.line([(46,22),(46,96)],'#C7D5DA',.65,(1,2))
    g.txt(31,106.8,'置换',8.2,GREY,'CN','middle')
    for a in angles:
        g.txt(x1(a),106.8,f'{a}°',8.2,GREY,'RN','middle')
    styles=[('circle',RUST,(),True),('diamond',TEAL,(3,2.8),True)]
    for j,method in enumerate(methods):
        shape,color,dash,filled=styles[j]
        key(g,135,58+j*11.5,method,styles[j])
        quart=[quartile([100*v for v in values(method,64,a,'path_error')]) for a in angles]
        xs=[x1(a) for a in angles]
        ribbon(g,xs,[y1(q[0]) for q in quart],[y1(q[2]) for q in quart],['#F7E4DA','#D8EFEC'][j])
        pts=[(x,y1(q[1])) for x,q in zip(xs,quart)]
        g.line(pts,color,1.25,dash)
        for x,y in pts:
            mark(g,shape,x,y,1.7,color,filled,.6)
        mark(g,shape,28+j*6,y1(100*quantile(values(method,64,-1,'path_error'),.5)),1.75,color,False,.8)
        # 两方法在零度的中位数完全重合，外圈保留 AdamW 的圆形记号。
        if j==1:
            g.circle(x1(0),y1(0),3.3,None,RUST,.65)
    g.save()
    g=Draw('rotation-b','旋转 90° 后的终点超额风险比',39,76)
    g.txt(1,10,'S2b',8.4,NAVY,'RB')
    g.txt(22,10,'旋转 90° 后的终点超额风险比',8.35,GREY)
    # 先在原始风险比上求五数概括，绘制时才投影到对数轴。
    assert all(abs(v-1)<5e-11 for c in conditions for v in values('Muon',c,90,'final_ratio'))
    x2=lambda v:54+37*math.log2(v)
    for tick in (1,2,4,8,16):
        x=x2(tick)
        g.line([(x,20),(x,94)],GRID if tick!=1 else '#84979F',.45 if tick!=1 else .72)
        g.txt(x,106.8,str(tick),8.2,GREY,'RN','middle')
    for i,c in enumerate(conditions):
        y=30.9+26.9*i
        g.txt(28,y+2.8,f'κ = {c}',8.2,GREY,'RN','end')
        for j,method in enumerate(methods):
            data=values(method,c,90,'final_ratio')
            a,b,m,d,e=[x2(v) for v in (min(data),*quartile(data),max(data))]
            color=[RUST,TEAL][j]; cy=y-5.55+j*11.1
            g.line([(a,cy),(e,cy)],color,.79)
            for x in [a,e]:
                g.line([(x,cy-2.2),(x,cy+2.2)],color,.85)
            g.path([('M',b,cy-4),('L',d,cy-4),('L',d,cy+4),('L',b,cy+4),('Z',)],['#F9DCCE','#C8E8E3'][j],color,.7)
            g.line([(m,cy-4),(m,cy+4)],color,1.58)
        if i<2:g.line([(1,y+13.45),(214,y+13.45)],'#EDF1F2',.52)
    g.save()

def time_series(dataset):
    p=WORK/'preparation'/'phase_budget_20261122'/dataset/'curves.csv'
    selected=[r for r in rows(p) if r['method']=='muon' and r['policy'] in ['early','uniform']]
    obs={(r['policy'],int(r['seed']),int(r['step'])):float(r['validation_ce']) for r in selected}
    seeds=sorted({s for _,s,_ in obs})
    steps=range(0,1201,100)
    assert len(obs)==len(selected) and len(seeds)==5
    assert set(obs)==set(product(['early','uniform'],seeds,steps))
    results={}
    for t in steps:
        diff=[obs['early',s,t]-obs['uniform',s,t] for s in seeds]
        center=mean(diff)
        half=2.7764451051977996*stdev(diff)/math.sqrt(5)
        results[t]=(center,center-half,center+half)
    assert results[1200][1]<0<results[1200][2]
    return results

def check_timing():
    series=[time_series(k) for k in ('mnist','fashion')]
    assert [round(s[300][0],3) for s in series]==[-.046,-.029]
    assert [round(s[1200][0],4) for s in series]==[.001,-.0018]
    g=Draw('check_timing','早期集中检查相对全程均匀检查的验证交叉熵差',49)
    panel(g,1,10,'a','全程')
    panel(g,222,10,'b','后半程放大')
    x1=lambda step:26+step*.145
    y1=lambda v:25-v*300
    x2=lambda step:263+(step-600)*.288
    y2=lambda v:50-v*2580
    for val in [0,-.1,-.2,-.3]:
        grid(g,22,204,y1(val),('0' if val==0 else f'{val:.1f}'.replace('-','−')),val==0)
    for val in [.01,0,-.01,-.02]:
        grid(g,254,445,y2(val),('0' if val==0 else f'{val:.2f}'.replace('-','−')),val==0)
    for step in [0,300,600,900,1200]:
        g.txt(x1(step),130,step,8.2,GREY,'RN','middle')
    for step in range(600,1201,100):
        g.txt(x2(step),130,step,8.2,GREY,'RN','middle')
    styles=[('circle',TEAL,(),True),('square',RUST,(3,2.5),False)]
    for j,s in enumerate(series):
        keys=list(s)
        ribbon(g,[x1(t) for t in keys],[y1(s[t][1]) for t in keys],[y1(s[t][2]) for t in keys],['#C7E5E1','#F6D8C9'][j])
    for j,s in enumerate(series):
        shape,color,dash,filled=styles[j]
        key(g,118,68+22*j,['手写数字','服饰分类'][j],styles[j])
        points=[(x1(t),y1(v[0])) for t,v in s.items()]
        g.line(points,color,1.1,dash)
        for x,y in points:
            mark(g,shape,x,y,1.43,color,filled,.67)
        for t in range(600,1201,100):
            mu,lo,hi=s[t]
            x=x2(t)+(-3.6 if j==0 else 3.6)
            g.line([(x,y2(lo)),(x,y2(hi))],color,.78)
            for v in [lo,hi]:
                g.line([(x-1.68,y2(v)),(x+1.68,y2(v))],color,.8)
            mark(g,shape,x,y2(mu),1.76,color,filled,.88)
    # 同一步的初始差严格为零，两个标记嵌套。
    mark(g,'square',x1(0),y1(0),2.25,RUST,False,.6)
    mark(g,'circle',x1(0),y1(0),.93,TEAL,True,.3)
    g.save()

if __name__=='__main__':
    rotation()
    check_timing()
