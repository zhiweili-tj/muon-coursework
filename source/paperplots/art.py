"""课程报告插图的共用矢量绘图函数，坐标原点在左上，单位为 PDF 点。"""
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean
from itertools import product
import csv, math, os
from html import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pypdfium2 as pdfium

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]
DATA=WORK/'results'
OUT=Path(os.environ.get('MUON_PLOT_OUTPUT',WORK/'reproduced'/'figures'))
OUT.mkdir(parents=True,exist_ok=True)
W,H=158*72/25.4,50*72/25.4
NAVY='#273E4B';GREY='#445B68';MUTED='#5A707D';GRID='#D8E2E5'
TEAL='#0D7975';RUST='#C05932';BLUE='#416789';LIGHT='#A9C3C5';WHITE='#FFFFFF'
SANS='Helvetica Neue, Helvetica, Arial, sans-serif'
CN='PingFang SC, Heiti SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif'

def register(key, path, index):
    spec=os.environ.get('MUON_'+key)
    if spec:
        path,_,idx=spec.partition('#')
        index=int(idx or '0')
    if not spec and not Path(path).exists():
        win=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
        fonts=Path("/usr/share/fonts/truetype")
        fallbacks={
            'CN':[win/"msyh.ttc",win/"simhei.ttf",fonts/"wqy/wqy-zenhei.ttc",fonts/"droid/DroidSansFallbackFull.ttf"],
            'RN':[win/"arial.ttf",fonts/"dejavu/DejaVuSans.ttf"],
            'RB':[win/"arialbd.ttf",fonts/"dejavu/DejaVuSans-Bold.ttf"]
        }
        match=next((f for f in fallbacks[key] if f.exists()),None)
        if match is None:raise FileNotFoundError("请用 MUON_"+key+" 指定 TrueType 字体，详见 README.md")
        path,index=str(match),0
    pdfmetrics.registerFont(TTFont(key,path,subfontIndex=index))
register('CN', '/System/Library/Fonts/STHeiti Light.ttc', 1)

register('RN', '/System/Library/Fonts/HelveticaNeue.ttc',0)
register('RB', '/System/Library/Fonts/HelveticaNeue.ttc',10)

def quantile(data,p):
    x=sorted(data);pos=(len(x)-1)*p
    lo,hi=math.floor(pos),math.ceil(pos)
    return x[lo]+(x[hi]-x[lo])*(pos-lo)

def cjk_font():
    # Choose the simplified-Chinese regular face by PostScript name.
    import glob,struct
    from shutil import which
    if not which('tectonic') or os.environ.get('MUON_CN'):
        return None
    for filename in glob.glob('/System/Library/AssetsV2/*Font*/*.asset/AssetData/PingFang.ttc'):
        with open(filename,'rb') as file:
            def read(fmt):
                return struct.unpack('>'+fmt,file.read(struct.calcsize('>'+fmt)))
            file.seek(8)
            offsets=read('I'*read('I')[0])
            for i,start in enumerate(offsets):
                file.seek(start+4)
                count=read('H')[0]
                file.read(6)
                tags={a:c for a,b,c,d in (read('4sIII') for _ in range(count))}
                off=tags[b'name']
                file.seek(off)
                _,count,first=read('HHH')
                for p,e,lang,id_,size,pos in [read('HHHHHH') for _ in range(count)]:
                    if id_==6:
                        file.seek(off+first+pos)
                        psname=file.read(size).decode('utf-16be' if p in [0,3] else 'latin-1')
                        if psname=='PingFangSC-Regular':
                            return (filename,i)
                        break
    return None

PING=cjk_font()
def set_labels(name,labels,W,H):
    from tempfile import TemporaryDirectory
    import subprocess,shutil
    # Embed the CFF glyphs as text in a vector PDF, keeping the TTF geometry layer.
    f,index=PING
    with TemporaryDirectory() as td:
        tmp=Path(td)
        shutil.copy2(OUT/(name+'.pdf'),tmp/'art.pdf')
        src=[r'\documentclass{article}\usepackage{graphicx,xcolor}',
             r'\usepackage[paperwidth='+str(W)+r'bp,paperheight='+str(H)+r'bp,margin=0bp,noheadfoot]{geometry}',
             r'\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\unitlength}{1bp}',
             r'\begin{document}\noindent\begin{picture}('+str(W)+','+str(H)+r')\put(0,0){\includegraphics[width='+str(W)+r'bp]{art.pdf}}']
        for x,y,text,size,ink,anchor in labels:
            tag=dict(start='l',end='r',middle='c')[anchor]
            src.append(r'\put('+str(x)+','+str(H-y)+r'){\makebox[0pt]['+tag+r']{\font\sfcn="['+f+':'+str(index)+r']" at '+str(size)+r'bp\sfcn\color[HTML]{'+ink[1:]+'}'+text.replace('%',r'\%')+'}}')
        src.append(r'\end{picture}\end{document}')
        (tmp/'label.tex').write_text('\n'.join(src))
        job=subprocess.run(['tectonic','--only-cached','--keep-logs','label.tex'],cwd=tmp,text=True,capture_output=True)
        if job.returncode:
            raise RuntimeError(job.stderr[-1200:])
        assert 'Missing character' not in (tmp/'label.log').read_text()
        placed=pdfium.PdfDocument(tmp/'label.pdf')
        assert len(placed)==1 and abs(placed[0].get_height()-H)<.1
        placed.close()
        shutil.copy2(tmp/'label.pdf',OUT/(name+'.pdf'))

class Draw:
    """同一套矢量坐标，PDF 嵌入字体，SVG 保留文字。所有长度均为 pt。"""
    def __init__(self,name,title,height=50,width=158):
        W=width*72/25.4
        self.w=W
        H=height*72/25.4
        self.h=H
        self.name=name;self.labels=[]
        self.c=Canvas(str(OUT/(name+'.pdf')),pagesize=(W,H),invariant=1,initialFontName='RN')
        self.c.setTitle(title);self.c.setCreator('Python / ReportLab');self.c.setAuthor('')
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W*25.4/72:.4f}mm" height="{H*25.4/72:.4f}mm" viewBox="0 0 {W} {H}">',
                  '<title>'+escape(title)+'</title>',
                  ('<desc>每列 108 对，零线上方为换向组领先，下方为参照组领先。按种子汇总后，换向当步相对差中位数为 13.28%，训练终点为 0.87%。108 对模型中，终点有 78 对由换向组领先，其中 28 对在相对第 16 或 32 步曾落后。</desc>' if name=='fork_persistence' else '<desc>'+escape(title)+'</desc>')]
        self.rect(0,0,W,H,'#FFFFFF')
    def shape(self,svg,fill=None,edge=None,width=.5):
        if fill:self.c.setFillColor(HexColor(fill))
        if edge:self.c.setStrokeColor(HexColor(edge))
        self.c.setLineWidth(width)
        self.c.setLineCap(1);self.c.setLineJoin(1)
        self.svg.append(svg+f' fill="{fill or "none"}" stroke="{edge or "none"}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>')
    def rect(self,x,y,w,h,fill):
        self.shape(f'<rect x="{x}" y="{y}" width="{w}" height="{h}"',fill)
        self.c.rect(x,self.h-y-h,w,h,fill=1,stroke=0)
    def circle(self,x,y,r,fill,edge=None,width=.5):
        self.shape(f'<circle cx="{x}" cy="{y}" r="{r}"',fill,edge,width)
        self.c.circle(x,self.h-y,r,fill=int(bool(fill)),stroke=int(bool(edge)))
    def line(self,coords,edge,width=.6,dash=()):
        self.path([('M',*coords[0])]+[('L',*p) for p in coords[1:]],None,edge,width,dash)
    def path(self,cmds,fill=None,edge=None,width=.50,dash=()):
        p=self.c.beginPath()
        for op,*q in cmds:
            arg=[self.h-v if i%2 else v for i,v in enumerate(q)]
            {'M':p.moveTo,'L':p.lineTo,'C':p.curveTo,'Z':p.close}[op](*arg)
        cmd=' '.join(op+' '+' '.join(f'{v:.5f}' for v in args) for op,*args in cmds)
        style=' stroke-dasharray="'+' '.join(str(z) for z in dash)+'"' if dash else ''
        self.shape(f'<path d="{cmd}"{style}',fill,edge,width)
        self.c.setDash(dash); self.c.drawPath(p,fill=int(bool(fill)),stroke=int(bool(edge)));self.c.setDash()
    def txt(self,x,y,value,size=9,ink=NAVY,font='CN',anchor='start'):
        txt=str(value)
        assert all(ord(c) in pdfmetrics.getFont(font).face.charToGlyph for c in txt),txt
        length=pdfmetrics.stringWidth(txt,font,size)
        x0=x-length*{'start':0,'middle':.5,'end':1}[anchor]
        if x0<-0.01 or x0+length>self.w+.05 or y>self.h or y-size<-1:
            raise ValueError((txt,x0,y,length))
        family=CN if font=='CN' else SANS
        weight=dict(CN=400,RN=400,RB=500)[font]
        self.c.setFillColor(HexColor(ink));self.c.setFont(font,size)
        if font=='CN' and PING:
            self.labels.append((x,y,txt,size,ink,anchor))
        else:
            self.c.drawString(x0,self.h-y,txt)
        self.svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{ink}" font-family="{family}" font-weight="{weight}" font-size="{size}" textLength="{length}" lengthAdjust="spacingAndGlyphs">{escape(txt)}</text>')
    def save(self):
        self.c.showPage();self.c.save()
        if self.labels: set_labels(self.name,self.labels,self.w,self.h)
        (OUT/(self.name+'.svg')).write_text('\n'.join(self.svg+['</svg>']),encoding='utf-8')
        doc=pdfium.PdfDocument(OUT/(self.name+'.pdf'))
        page=doc[0]
        for ext,scale in [('.png',600/72),('-preview.png',3.4)]:
            bmp=page.render(scale=scale);im=bmp.to_pil()
            im.save(OUT/(self.name+ext),dpi=(round(72*scale),)*2)
            bmp.close()
        page.close();doc.close()

def swarm(v,spacing):
    """逐点沿着与数值正交的方向排开，保持真实坐标。"""
    result=[0.]*len(v);done=[]
    for i in sorted(range(len(v)),key=lambda i:v[i]):
        others=[j for j in done if v[i]-v[j]<spacing]
        possible=[0.]
        for j in others:
            dy=math.sqrt(max(spacing**2-(v[i]-v[j])**2,0))
            possible.extend([result[j]+dy,result[j]-dy])
        result[i]=next(y for y in sorted(possible,key=abs) if all((v[i]-v[j])**2+(y-result[j])**2>spacing*spacing-1e-7 for j in others))
        done.append(i)
    return result



def rows(name):
    with (DATA/name).open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))

def diamond(g,x,y,r,fill,edge=None,width=.55):
    g.path([('M',x-r,y),('L',x,y-r),('L',x+r,y),('L',x,y+r),('Z',)],fill,edge,width)

def grid(g,x1,x2,y,label,zero=False):
    g.line([(x1,y),(x2,y)],'#83979F' if zero else '#DBE4E5',.67 if zero else .4)
    g.txt(x1-5,y+2.75,label,8.1,GREY,'RN','end')

def panel(g,x,y,tag,label):
    g.txt(x,y,tag,9.4,NAVY,'RB')
    g.txt(x+12.7,y,label,8.45,GREY,'CN')
