"""Paired orthogonal coordinate changes in stochastic linear matrix regression."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
M, N = 8, 12
STEPS, BATCH, TRAIN_SIZE = 96, 32, 768
SHRINK = 0.0001
DEV = [391001, 391002, 391003]
SEEDS = list(range(392001, 392013))
METHODS = ("AdamW", "Muon")
CONDITIONS = (1, 16, 64)
ANGLES = (0, 15, 30, 45, 60, 90)
RATES = (.003, .01, .03, .1, .3)


def save(filename, rows):
    with (ROOT/filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def orthogonal_basis(rng, dimension):
    q, r = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    return q * np.sign(np.diag(r))


def rotation(basis, angle):
    # Independent orthogonal planes share the same principal rotation angle.
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    block = np.kron(np.eye(len(basis)//2), np.array([[c,-s],[s,c]]))
    return basis @ block @ basis.T


def regression(seed, condition):
    rng = np.random.default_rng(seed)
    cov = np.geomspace(1, condition, N)
    cov /= cov.mean()
    target = rng.normal(size=(M,N)) / np.sqrt(N)
    initial = rng.normal(size=(M,N)) * .1 / np.sqrt(N)
    x = rng.normal(size=(TRAIN_SIZE,N)) * np.sqrt(cov)
    y = x @ target.T + .08*rng.normal(size=(TRAIN_SIZE,M))
    batches = rng.integers(TRAIN_SIZE, size=(STEPS,BATCH))
    return cov, target, initial, x, y, batches


def bases(seed):
    rng = np.random.default_rng(seed+200000)
    qu, qv = orthogonal_basis(rng,M), orthogonal_basis(rng,N)
    pu = np.eye(M)[rng.permutation(M)] * rng.choice([-1.,1.], M)
    pv = np.eye(N)[rng.permutation(N)] * rng.choice([-1.,1.], N)
    yield "signed_permutation", -1, pu, pv
    # R(0) is exactly identity, keeping this a strict implementation control.
    for a in ANGLES:
        u,v = (np.eye(M), np.eye(N)) if a==0 else (rotation(qu,a),rotation(qv,a))
        yield "rotation", a, u, v


def path(method, rate, initial, x, y, batches):
    w = initial.copy()
    first = np.zeros_like(w)
    second = np.zeros_like(w)
    history = [w.copy()]
    for t, batch in enumerate(batches, start=1):
        xb = x[batch]
        grad = (xb @ w.T - y[batch]).T @ xb / (M*len(batch))
        if method=="AdamW":
            first = .9*first + .1*grad
            second = .95*second + .05*grad**2
            step = (first/(1-.9**t)) / (np.sqrt(second/(1-.95**t))+1e-8)
        else:
            first = .95*first + .05*grad
            h = .95*first + .05*grad
            step = h / (np.linalg.norm(h)+1e-7)
            for _ in range(5):
                gram = step @ step.T
                step = 3.4445*step + (-4.7750*gram+2.0315*(gram@gram)) @ step
            step *= .2*np.sqrt(max(M,N))
        multiplier = .1 + .45*(1+np.cos(np.pi*(t-1)/(STEPS-1)))
        w = (1-SHRINK*multiplier)*w - rate*multiplier*step
        history.append(w.copy())
    return np.asarray(history)


def excess(w, target, cov):
    # Exact population prediction risk above the known noise floor.
    return np.sum((w-target)**2*cov, axis=(-1,-2))/(2*M)


def tune():
    scores = []
    for method in METHODS:
        for rate in RATES:
            for seed in DEV:
                for k in CONDITIONS:
                    cov,target,initial,x,y,batches = regression(seed,k)
                    w = path(method,rate,initial,x,y,batches)
                    score = float(excess(w[-1],target,cov)/excess(initial,target,cov))
                    scores.append(dict(method=method,rate=rate,seed=seed,condition=k,
                                       final_relative_risk=score))
    save("development.csv",scores)
    return {m:min(RATES,key=lambda rate:np.mean([r["final_relative_risk"] for r in scores
                   if r["method"]==m and r["rate"]==rate])) for m in METHODS}


def run():
    selected = tune()
    end, curves = [], []
    for seed in SEEDS:
        transforms = list(bases(seed))
        for k in CONDITIONS:
            cov,target,initial,x,y,batches = regression(seed,k)
            for method,rate in selected.items():
                base = path(method,rate,initial,x,y,batches)
                base_risk = excess(base,target,cov)
                denominator = np.sum((base[1:]-initial)**2)
                for kind,angle,u,v in transforms:
                    np.testing.assert_allclose(u.T@u,np.eye(M),atol=3e-14)
                    np.testing.assert_allclose(v.T@v,np.eye(N),atol=3e-14)
                    init2,xx,yy = u@initial@v.T, x@v.T, y@u.T
                    np.testing.assert_allclose(xx@init2.T-yy,(x@initial.T-y)@u.T,atol=3e-14)
                    rotated = path(method,rate,init2,xx,yy,batches)
                    mapped = u.T@rotated@v
                    err = np.linalg.norm(mapped-base,axis=(1,2))
                    risks = excess(mapped,target,cov)
                    path_error = float(np.sqrt(np.sum(err[1:]**2)/denominator))
                    tags=dict(method=method,rate=rate,seed=seed,condition=k,kind=kind,angle=angle)
                    if kind=="rotation" and angle==0: assert path_error==0
                    end.append(dict(**tags,path_error=path_error,base_risk=base_risk[-1],
                                    transformed_risk=risks[-1],final_ratio=risks[-1]/base_risk[-1]))
                    for t in (0,1,8,24,48,72,96):
                        curves.append(dict(**tags,step=t,weight_distance=err[t],
                                           base_risk=base_risk[t],transformed_risk=risks[t]))
    assert len(end)==len(SEEDS)*len(CONDITIONS)*len(METHODS)*(len(ANGLES)+1)
    save("endpoints.csv",end)
    save("trajectories.csv",curves)
    print("selected",selected)
    for method in METHODS:
        control=[r for r in end if r["method"]==method and r["kind"]=="signed_permutation"]
        print(method,"signed control max difference",max(r["path_error"] for r in control))
        for k in CONDITIONS:
            sub=[r for r in end if r["condition"]==k and r["method"]==method and r["angle"]==90]
            print(method,k,"median path %, final risk ratio and q25/q75",
                  np.median([r["path_error"] for r in sub])*100,
                  np.quantile([r["final_ratio"] for r in sub],[.25,.5,.75]))


if __name__=="__main__":
    run()

