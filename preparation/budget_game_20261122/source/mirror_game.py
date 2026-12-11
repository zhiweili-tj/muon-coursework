"""Entropy mirror descent and Mirror-Prox on the seven-by-four empirical regret game."""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
CHECKS = (2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384)
ETAS = (.25,.5,1.)


def load_matrix(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    lookup = {(r["policy"], r["scenario"]):float(r["regret"]) for r in rows}
    assert len(rows) == len(lookup) == 28
    return np.array([[lookup[p,s] for s in scenarios] for p in policies])


def softmax(z):
    weights = np.exp(z-z.max())
    return weights/weights.sum()


def bounds(r,x,y):
    return (r@y).min(), (x@r).max()


def simulate(r, eta, method, value):
    a = r/r.max()
    nx,ny=r.shape
    lx,ly=np.zeros(nx),np.zeros(ny)
    sx,sy=np.zeros(nx),np.zeros(ny)
    cost=1 if method == "MD" else 2
    rows=[]
    for k in range(1, max(CHECKS)//cost+1):
        x,y=softmax(lx),softmax(ly)
        fx,fy=a@y, x@a
        if method=="MP":
            hx,hy=softmax(lx-eta*fx),softmax(ly+eta*fy)
            fx,fy=a@hy, hx@a
        else:
            hx,hy=x,y
        # Both corrections originate from the current iterate.
        lx-=eta*fx
        ly+=eta*fy
        # Recentring log-weights preserves very small masses and projected iterates.
        lx-=lx.max()
        ly-=ly.max()
        sx+=hx
        sy+=hy
        calls=k*cost
        if calls in CHECKS:
            for kind,xx,yy in (("average",sx/k,sy/k),("last",softmax(lx),softmax(ly))):
                lower,upper=bounds(r,xx,yy)
                assert lower-1e-11 <= value <= upper+1e-11
                rows.append(dict(algorithm=method,eta=eta,payoff_calls=calls,iterate=kind,
                                 lower=lower,upper=upper,saddle_gap=max(0.,upper-lower),
                                 value_lp=value))
    return rows


def main():
    out=ROOT/"results"
    r=load_matrix(out/"payoff.csv")
    n=r.shape[0]
    solution=linprog([0.]*n+[1.],A_ub=np.column_stack((r.T,-np.ones(r.shape[1]))),
                     b_ub=np.zeros(r.shape[1]),A_eq=[[1.]*n+[0.]],b_eq=[1.],
                     bounds=[(0,None)]*n+[(None,None)],method="highs")
    assert solution.success
    records=[]
    for eta in ETAS:
        for method in ("MD","MP"):
            records.extend(simulate(r,eta,method,solution.fun))
    with (out/"mirror_convergence.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for row in records:
        if row["eta"]==.5 and row["payoff_calls"]==max(CHECKS):
            print(row)


if __name__=="__main__":
    main()
