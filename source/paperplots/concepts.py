"""图 1、2 和 S1。路径和截面按解析式绘制，矩阵迭代的量取自原始实验表。"""
from art import *

def marker(g,kind,x,y,r,col):
    if kind=='o':g.circle(x,y,r,col,WHITE,.58)
    elif kind=='d':diamond(g,x,y,r+.5,col,WHITE,.58)
    elif kind=='s':g.rect(x-r*.85,y-r*.85,1.7*r,1.7*r,col)
    else:g.path([('M',x,y-r*1.26),('L',x-r*1.18,y+r*.91),('L',x+r*1.18,y+r*.91),('Z',)],col,WHITE,.45)

def local():
    g=Draw('local_descent','从同一权重出发的两条路径与沿途损失',54)
    panel(g,2,10,'a','两个对角元素的变化')
    panel(g,239,10,'b','沿两条路径的损失')
    # 左图横纵等比例，等高线在绘图区边缘按角度截断。
    scale=35.2
    fx=lambda u:65+u*scale
    fy=lambda v:75-v*scale
    for r in [math.sqrt(.5),1,math.sqrt(2),2,math.sqrt(7),math.sqrt(10)]:
        arc=[]
        for step in range(721):
            a=2*math.pi*step/720
            p=(fx(r*math.cos(a)),fy(r*math.sin(a)))
            if 9<p[0]<213 and 20<p[1]<130 and not (p[0]<fx(0) and r>=2) and not (70<p[0]<95 and 79<p[1]<91) and not (77<p[0]<109 and 116<p[1]<127):arc.append(p)
            else:
                if len(arc)>1:g.line(arc,'#D8E3E5',.45)
                arc=[]
        if len(arc)>1:g.line(arc,'#D8E3E5',.45)
    g.line([(9,fy(0)),(207,fy(0))],'#9CB3B8',.65)
    g.line([(fx(0),130),(fx(0),20)],'#9CB3B8',.65)
    g.txt(212,77.6,'x',9,GREY,'RN')
    g.txt(58,23.3,'y',9,GREY,'RN','middle')
    px=lambda t:249+t*52
    py=lambda v:123-v*19.25
    for i in range(6): grid(g,249,439,py(i),str(i),i==0)
    for i in range(4):g.txt(px(i),135.5,i,8.2,GREY,'RN','middle')
    g.txt(344,149,'步长',8.15,GREY,'CN','middle')
    for i,(dx,dy,c,k,dash,label) in enumerate([(-1,-1,TEAL,'d',(),'负极因子'),(-1,-1/3,RUST,'o',(4,2.1),'归一化负梯度')]):
        best=-(3*dx+dy)/(dx*dx+dy*dy)
        a,b=3+dx*best,1+dy*best
        loss=lambda t:((3+t*dx)**2+(1+t*dy)**2)/2
        assert abs(loss(best)-(1-i))<1e-12 and abs(best-(2+i))<1e-12
        g.line([(fx(3),fy(1)),(fx(a),fy(b))],c,1.44,dash)
        marker(g,k,fx(a),fy(b),2.75,c)
        t=[3.65*j/300 for j in range(301)]
        g.line([(px(s),py(loss(s))) for s in t],c,1.43,dash)
        marker(g,k,px(best),py(loss(best)),2.8,c)
        lx=358;ly=39+i*14
        g.line([(lx,ly),(lx+18,ly)],c,1.22,dash)
        marker(g,k,lx+9,ly,2.2,c)
        g.txt(lx+23,ly+2.7,label,8.15,GREY)
    g.circle(fx(3),fy(1),2.45,NAVY,WHITE,.5)
    g.circle(px(0),py(5),2.45,NAVY,WHITE,.5)
    g.txt(179,38,'(3, 1)',8.5,NAVY,'RN')
    g.txt(72,88,'(0, 0)',8.45,RUST,'RN')
    g.txt(93,124,'(1, −1)',8.45,TEAL,'RN','middle')
    g.txt(px(2),96,'(2, 1)',8.35,TEAL,'RN','middle')
    g.txt(px(3),115,'(3, 0)',8.35,RUST,'RN','middle')
    g.save()

def polar():
    r=rows('polar_accuracy.csv')
    m={(int(a['condition']),a['iterations']):a for a in r}
    kk=[1,10,100,1000]
    assert len(m)==len(r)==16 and set(m)==set(product(kk,['1','3','5','exact']))
    g=Draw('polar_accuracy','矩阵条件数、极因子近似误差与保留的一阶降幅',53)
    panel(g,2,10,'a','极因子近似误差')
    panel(g,232,10,'b','五次迭代后的一阶降幅比')
    for j,left in enumerate([26,260]):
        x=lambda k:left+49.6*math.log10(k)
        y=lambda v:119-85*v
        for v in [0,.25,.5,.75,1]:
            lab=f'{v:g}' if j==0 else f'{v:.0%}'
            grid(g,left,left+180,y(v),lab,j==0 and v==0 or j==1 and v==1)
        for k in kk:g.txt(x(k),132,k,8.15,GREY,'RN','middle')
        g.txt(left+74.4,146,'矩阵条件数',8.25,GREY,'CN','middle')
        curves=[('1','delta','s',MUTED,(1,2.1),'1 次'),('3','delta','t',BLUE,(3.8,2.2),'3 次'),('5','delta','o',TEAL,(),'5 次')] if j==0 else [('5','gain','o',TEAL,(),'实测'),('5','lower_gain','s',RUST,(3.6,2),'下界')]
        for h,f,kind,col,style,label in curves:
            pts=[(x(k),y(float(m[k,h][f]))) for k in kk]
            g.line(pts,col,1.28,style)
            for a,b in pts:marker(g,kind,a,b,2.28,col)
            shift=-5 if h=='1' else 6 if h=='3' else 0
            g.txt(pts[-1][0]+8,pts[-1][1]+2.8+shift,label,8.3,col)
    assert round(float(m[1000,'5']['gain'])*100,1)==81.1
    for row in r:assert abs(1-float(row['lower_gain'])-float(row['delta']))<1e-12
    g.save()

def ellipse(g,x,y,w,h,color,tint):
    pts=[(x+w*math.cos(j*math.pi/120),y+h*math.sin(j*math.pi/120)) for j in range(240)]
    g.path([('M',*pts[0])]+[('L',*v) for v in pts[1:]]+[('Z',)],tint,color,1.15)

def arrow(g,a,b,c,width):
    theta=math.atan2(b[1]-a[1],b[0]-a[0])
    def p(dx,dy):
        return (b[0]-dx*math.cos(theta)-dy*math.sin(theta),b[1]-dx*math.sin(theta)+dy*math.cos(theta))
    g.line([a,p(2,0)],c,width)
    g.path([('M',*b),('L',*p(5.6,2.15)),('L',*p(5.6,-2.15)),('Z',)],c)

def geometry():
    # 同一幅图内横、纵两方向单位长度相同，右图两个形状共享同一半径。
    g=Draw('final_geometry','椭圆约束下的最优方向与单位圆的两种像',47)
    panel(g,2,10,'a','坐标缩放与下降方向')
    panel(g,235,10,'b','同一单位圆的两种像')
    d1,d2=1.7,.45
    k=57;ox,oy=100,76
    p=lambda u,v:(ox+u*k,oy-v*k)
    pd=(d1/math.sqrt(d1+d2),d2/math.sqrt(d1+d2))
    assert abs(pd[0]**2/d1+pd[1]**2/d2-1)<1.e-12
    ellipse(g,ox,oy,k*math.sqrt(d1),k*math.sqrt(d2),TEAL,'#E6F2F0')
    g.line([p(-1.50,0),p(1.64,0)],'#90AAB1',.58)
    g.line([p(0,-.82),p(0,.91)],'#90AAB1',.58)
    g.line([p(pd[0]-.30,pd[1]+.30),p(pd[0]+.34,pd[1]-.34)],RUST,.8,(2.4,1.9))
    r=1/math.sqrt(1/d1+1/d2)
    arrow(g,(ox,oy),p(r,r),MUTED,1.1)
    arrow(g,(ox,oy),p(*pd),TEAL,1.5)
    g.txt(123,32,'−g',9.0,MUTED,'RN')
    g.txt(173,54,'−Dg',9.0,TEAL,'RB')
    g.txt(197,79,'h₁',8.7,GREY,'RN')
    g.txt(86,28,'h₂',8.7,GREY,'RN')
    # 两种变换并列给出。虚线圆为同一参照，实线为各自的像。
    for cx,rx,col,bg,label in [(294,3,RUST,'#FCEDE5','G = diag(3, 1)'),(412,1,TEAL,'#E4F2EF','P(G) = I₂')]:
        unit=19.1;cy=70
        ellipse(g,cx,cy,unit*rx,unit,col,bg)
        if rx==3:
            pts=[(cx+unit*math.cos(j*math.pi/120),cy+unit*math.sin(j*math.pi/120)) for j in range(241)]
            g.line(pts,MUTED,.67,(2.1,2.1))
        g.line([(cx-unit*rx,cy),(cx+unit*rx,cy)],col,.56)
        g.line([(cx,cy-unit),(cx,cy+unit)],col,.56)
        g.circle(cx,cy,1.5,col)
        g.txt(cx,108,label,8.5,NAVY,'RN','middle')
    g.save()
if __name__=='__main__':local();polar();geometry()
