"""按论文编号重绘图件。只读本地实验记录，不调用训练程序。"""
import argparse
import os
import sys
import shutil, csv, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from importlib import import_module

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'/'paperplots'))
FIGURES={
    '1':'concepts.local', '2':'concepts.polar', '3':'evidence.reg', '4':'momentum.trials',
    '5':'switch.plot', '6':'momentum.endpoints', '7':'paired.horizon_plot', '8':'evidence.fashion',
    'S1':'concepts.geometry', 'S2':'sensitivity.rotation',
    'S3':'paired.budget_plot', 'S4':'sensitivity.check_timing'
}
def paired_table(out):
    """以组内较低训练损失确定领先方，核对原生表格后附上已导出的矢量稿。"""
    with (ROOT/'results/one_step_followup_forks.csv').open(encoding='utf-8-sig',newline='') as fh:
        groups={}
        for r in csv.DictReader(fh):
            key=tuple(int(r[col]) for col in ('seed','condition','fork'))
            step=int(r['step'])
            row=groups.setdefault(key,{})
            assert step not in row and step==int(r['horizon'])+key[2]-1
            diff=float(r['loss_reference'])-float(r['loss_branch'])
            assert diff!=0
            row[step]=int(diff<0)
    assert len(groups)==108
    n=[[0,0],[0,0]]
    for (_,_,fork),v in groups.items():
        n[v[fork+15]][v[96]]+=1
    expected=[str(x) for row in n for x in [*row,sum(row)]]+[str(sum(col)) for col in zip(*n)]+[str(len(groups))]
    stem=ROOT/'figures/fork-pairs'
    with zipfile.ZipFile(stem.with_suffix('.pptx')) as z:
        slide=ET.fromstring(z.read('ppt/slides/slide1.xml'))
        text=[t.text.strip() for t in slide.findall('.//{*}tbl//{*}t') if t.text and t.text.strip().isdigit()]
        assert text==expected, (text,expected)
    for ext in ('.pptx','.pdf'):
        src=stem.with_suffix(ext)
        if src.resolve()!=(out/src.name).resolve():
            shutil.copy2(src,out/src.name)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('figures',nargs='*',help='例如 1 5 S2。留空重绘全部。')
    ap.add_argument('--output',type=Path,default=ROOT/'reproduced'/'figures')
    args=ap.parse_args()
    todo=[t.upper() for t in args.figures] or list(FIGURES)
    if set(todo)-FIGURES.keys():ap.error('图号可选 '+', '.join(FIGURES))
    os.environ['MUON_PLOT_OUTPUT']=str(args.output.resolve())
    for k in todo:
        module,func=FIGURES[k].split('.')
        print('图 '+k,flush=True)
        getattr(import_module(module),func)()
        # 矩阵回归的隔离复算目录只有原始记录，没有预排的 PPTX。
        if k=='5' and (ROOT/'figures/fork-pairs.pptx').is_file():
            paired_table(args.output)
    # 三种实验的分支示意由 PowerPoint 原生图元绘制，沿用与原稿相同的图源和导出件。
    if not args.figures:
        for ext in ('pptx','pdf'):
            src=ROOT/'figures'/('experiment-design.'+ext)
            if src.resolve()!=(args.output/src.name).resolve():
                shutil.copy2(src,args.output/src.name)
    print('图件保存在',args.output.resolve())
