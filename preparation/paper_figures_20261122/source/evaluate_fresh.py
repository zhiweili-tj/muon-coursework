"""Evaluate three V14 deployment rules on seeds untouched by the original matrix fit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT.parent / "budget_game_20261122" / "results"
POLICIES = ("early", "middle", "late", "uniform", "rank_high", "rank_low", "random_clock")
MODELS = ("minimax_pure", "minimax_mixed", "uniform_lottery")
METHODS = ("adamw", "muon")
DATASETS = ("mnist", "fashion")
SCENES = tuple(f"{d}_{m}" for d in DATASETS for m in METHODS)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def frozen_weights(folder=None):
    folder = ROOT / "fresh" if folder is None else folder
    capsule = json.loads((folder / "frozen_policies.json").read_text(encoding="utf-8"))
    w = np.array([[capsule["weights"][m][p] for p in POLICIES] for m in MODELS])
    weight = {(r["model"],r["policy"]):float(r["weight"]) for r in read(LEGACY/"equilibrium.csv")}
    np.testing.assert_allclose(w, [[weight[m,p] for p in POLICIES] for m in MODELS], rtol=0, atol=1e-13)
    assert np.all(w >= 0)
    np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-12)
    return w


def load_runs(folder, ds):
    rows = read(folder/ds/"runs.csv")
    seeds = sorted({int(r["seed"]) for r in rows})
    old = read(ROOT.parent/"phase_budget_20261122"/ds/"runs.csv")
    assert len(seeds)==6 and len(rows)==6*len(POLICIES)*len(METHODS)
    assert not set(seeds)&{int(r["seed"]) for r in old}
    lookup = {(int(r["seed"]),r["policy"],r["method"]):r for r in rows}
    assert len(lookup)==len(rows)
    cube = np.empty((len(seeds),len(POLICIES),len(METHODS)))
    for i,s in enumerate(seeds):
        for j,p in enumerate(POLICIES):
            for k,m in enumerate(METHODS):
                row = lookup[s,p,m]
                assert int(row["steps"]) == 1200 and int(row["decision_events"]) == 40
                assert row["status"]=="ok" and row["test_accessed"].lower()=="false"
                cube[i,j,k] = float(row["validation_ce"])
    assert np.isfinite(cube).all()
    return seeds, cube


def regrets(ce, w):
    expected = np.einsum("ma,...as->...ms",w,ce)
    return expected - ce.min(axis=-2)[...,None,:]


def evaluate(folder, out):
    out.mkdir(exist_ok=True,parents=True)
    w = frozen_weights(folder)
    data = {ds:load_runs(folder,ds) for ds in DATASETS}
    declared = json.loads((folder / "frozen_policies.json").read_text(encoding="utf-8"))["seeds"]
    for ds in DATASETS:
        assert data[ds][0] == sorted(declared[ds])
    assert not set(data["mnist"][0])&set(data["fashion"][0])
    mean_ce = np.concatenate([data[d][1].mean(0) for d in DATASETS],axis=1)
    fresh = regrets(mean_ce,w)
    weights_old = {(r["policy"],r["scenario"]):float(r["mean_ce"]) for r in read(LEGACY/"payoff.csv")}
    fit_ce = np.array([[weights_old[p,s] for s in SCENES] for p in POLICIES])
    fit = regrets(fit_ce,w)
    expected_fit = {r["model"]:float(r["worst_regret"]) for r in read(LEGACY/"model_scores.csv")}
    np.testing.assert_allclose(fit.max(axis=1),[expected_fit[m] for m in MODELS],atol=1e-12)

    rng = np.random.default_rng(90217)
    # One vector of indices per data set and replicate; paired optimizers/arms remain intact.
    sampled = [data[d][1][rng.integers(0,6,size=(20000,6))].mean(axis=1) for d in DATASETS]
    resample_risks = regrets(np.concatenate(sampled,axis=-1),w).max(axis=-1)
    assert resample_risks.shape==(20000,len(MODELS))
    risk_rows, scen_rows, comparison, seed_rows, ce_rows = [],[],[],[],[]
    for k,m in enumerate(MODELS):
        low,high = np.quantile(resample_risks[:,k],[.025,.975])
        risk_rows.append(dict(model=m,fit_risk=fit[k].max(),fresh_risk=fresh[k].max(),
                              sensitivity_low=low,sensitivity_high=high,
                              worst_scene=SCENES[fresh[k].argmax()],mean_regret=fresh[k].mean()))
        for j,s in enumerate(SCENES):
            scen_rows.append(dict(model=m,scenario=s,fit_regret=fit[k,j],fresh_regret=fresh[k,j],
                                  fresh_expected_ce=float(w[k]@mean_ce[:,j])))
    for j,s in enumerate(SCENES):
        for i,p in enumerate(POLICIES):
            ce_rows.append(dict(policy=p,scenario=s,mean_ce=mean_ce[i,j],regret=mean_ce[i,j]-min(mean_ce[:,j])))
    for left,right in ((1,0),(1,2),(2,0)):
        diff = resample_risks[:,left]-resample_risks[:,right]
        lo,hi = np.quantile(diff,[.025,.975])
        comparison.append(dict(left=MODELS[left],right=MODELS[right],fresh_delta=fresh[left].max()-fresh[right].max(),
                               sensitivity_low=lo,sensitivity_high=hi,bootstrap_repeats=len(diff)))
    by_scene=[]
    for ds,(seeds,cube) in data.items():
        delta=np.einsum("a,nam->nm",w[1]-w[0],cube)
        for k,m in enumerate(METHODS):
            vals=delta[:,k]
            avg=vals.mean()
            half=t.ppf(.975,5)*vals.std(ddof=1)/np.sqrt(6)
            by_scene.append(dict(dataset=ds,optimizer=m,mean_delta=avg,ci_low=avg-half,ci_high=avg+half))
            seed_rows.extend(dict(dataset=ds,optimizer=m,seed=s,ce_delta=v) for s,v in zip(seeds,vals))
    combinations=[]
    for i,s in enumerate(data["mnist"][0]):
        for j,tseed in enumerate(data["fashion"][0]):
            both=np.concatenate((data["mnist"][1][i],data["fashion"][1][j]),axis=1)
            rr=regrets(both,w)
            for k,m in enumerate(MODELS):
                combinations.append(dict(mnist_seed=s,fashion_seed=tseed,model=m,worst_regret=rr[k].max()))
    for name,rows in (("fresh_risk",risk_rows),("scenario",scen_rows),("fresh_payoff",ce_rows),("risk_contrasts",comparison),
                      ("paired_ce",by_scene),("per_seed_ce",seed_rows),("paired_seed_scenarios",combinations)):
        write(out/(name+".csv"),rows)
    for row in comparison: print(row)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh",type=Path,default=ROOT/"fresh")
    parser.add_argument("--output",type=Path,default=ROOT/"analysis")
    opts=parser.parse_args()
    evaluate(opts.fresh,opts.output)
