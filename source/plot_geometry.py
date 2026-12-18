"""Draw the two analytic examples in the final report; all values are exact."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib.font_manager import findfont

ROOT = Path(__file__).resolve().parents[1]
INK, TEAL, CLAY = '#253747', '#176A6B', '#AF593D'
MUTED, GRID = '#576775', '#9FAFB4'

def arrow(ax, start, end, color, *, lw=1.15, size=8):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', color=color,
                                 linewidth=lw, mutation_scale=size, shrinkA=0, shrinkB=0))

def metric(ax):
    # D=diag(1.7,.45). For g=(-1,-1), the linear objective is minimized at this boundary point.
    d = np.array([1.7,.45])
    optimal = d / np.sqrt(d.sum())
    ax.add_patch(Ellipse((0,0),2*np.sqrt(d[0]),2*np.sqrt(d[1]),fc='#E5F0EE',ec=TEAL,lw=1.2))
    ax.plot([-1.47,1.58],[0,0],c=GRID,lw=.65)
    ax.plot([0,0],[-.77,.88],c=GRID,lw=.65)
    u = np.array([.61,.61])
    arrow(ax,(0,0),u,MUTED)
    arrow(ax,(0,0),optimal,TEAL,lw=1.55)
    ax.scatter(*optimal,s=13,c=TEAL,zorder=4)
    ax.plot([optimal[0]-.26,optimal[0]+.31],[optimal[1]+.26,optimal[1]-.31],
            color=CLAY,lw=.75,ls=(0,(3,2)))
    ax.text(.46,.66,r'$-g$',ha='center',color=MUTED)
    ax.text(1.25,.39,r'$-Dg$',ha='left',color=TEAL)
    ax.text(1.63,-.09,r'$h_1$',ha='center')
    ax.text(-.09,.87,r'$h_2$',ha='right')
    ax.set(xlim=(-1.53,1.86),ylim=(-.86,1.04),aspect='equal')
    ax.axis('off')

def spectrum(ax):
    # Same scale on both sides. Each shape is the image of the unit circle.
    t=np.linspace(0,2*np.pi,361)
    scale=.34
    for x,singular,colour,pale,label in [
            (1.02,(3,1),CLAY,'#F6E9E3',r'$G=\mathrm{diag}(3,1)$'),
            (3.25,(1,1),TEAL,'#E5F0EE',r'$P(G)=I_2$')]:
        w,h=np.array(singular)*scale
        ax.fill(x+w*np.cos(t),h*np.sin(t),color=pale,ec=colour,lw=1.25,zorder=2)
        ax.plot([x-w,x+w],[0,0],color=colour,lw=.7,zorder=3)
        ax.plot([x,x],[-h,h],color=colour,lw=.7,zorder=3)
        ax.scatter(x,0,s=5,c=colour,zorder=4)
        ax.text(x,-.58,label,ha='center',va='center',fontsize=9.3)
    arrow(ax,(2.16,0),(2.72,0),MUTED,lw=.85,size=7)
    ax.set(xlim=(-.15,3.76),ylim=(-.94,.78),aspect='equal')
    ax.axis('off')

def main():
    families=('Hiragino Sans GB', 'Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'WenQuanYi Micro Hei', 'SimHei')
    for family in families:
        try:
            findfont(family,fallback_to_default=False)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC and restart Matplotlib.")
    plt.rcParams.update({'font.family':[family,'DejaVu Sans'],'mathtext.fontset':'stix',
                         'font.size':9,'text.color':INK,'svg.fonttype':'none','axes.unicode_minus':False})
    fig=plt.figure(figsize=(158/25.4,51/25.4),facecolor='white')
    for x,letter,title in [(.015,'a','AdamW 的坐标尺度'),(.505,'b','Muon 的理想矩阵方向')]:
        fig.text(x,.92,letter,fontsize=10,fontweight='bold',va='center',ha='left')
        fig.text(x+.038,.92,title,fontsize=9.1,fontweight='bold',va='center',ha='left')
    metric(fig.add_axes([.013,.08,.458,.71]))
    spectrum(fig.add_axes([.51,.055,.47,.76]))
    out=ROOT/'figures'
    out.mkdir(exist_ok=True)
    fig.savefig(out/'final_geometry.png',dpi=600)
    fig.savefig(out/'final_geometry.svg')
    fig.savefig(out/'final_geometry.pdf')
    plt.close(fig)

if __name__=='__main__':
    main()
