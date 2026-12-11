"""Solve ex-ante deployment games on paired model endpoints and score held-out seeds."""
import argparse
import csv
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("early", "middle", "late", "uniform", "rank_high", "rank_low", "random_clock")
DATASETS = ("mnist", "fashion")
METHODS = ("adamw", "muon")
SCENARIOS = tuple(f"{ds}_{m}" for ds in DATASETS for m in METHODS)


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_endpoints(directory):
    blocks, seeds, observations = [], [], []
    for dataset in DATASETS:
        with (directory/dataset/"runs.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["policy"] in ACTIONS]
        keys = {(r["policy"],r["method"],int(r["seed"])):r for r in rows}
        ids = sorted({k[2] for k in keys})
        assert len(rows) == len(keys) == 70 and len(ids) == 5
        seeds.append(ids)
        for method in METHODS:
            block = np.empty((len(ACTIONS),len(ids)))
            for i, action in enumerate(ACTIONS):
                for k, seed in enumerate(ids):
                    r = keys[action,method,seed]
                    assert r["status"]=="ok" and r["test_accessed"]=="False"
                    assert int(r["steps"])==1200 and int(r["decision_events"])==40
                    assert int(r["extra_forwards"])==200 and int(r["extra_hidden_backward_passes"])==80
                    block[i,k] = float(r["validation_ce"])
                    observations.append(dict(dataset=dataset,method=method,seed=seed,policy=action,
                                             validation_ce=block[i,k],searches=40))
            blocks.append(block)
    return np.stack(blocks,axis=1),seeds,observations


def regrets(ce):
    return ce-ce.min(axis=0)


def vertices(cap, scenario_count):
    remaining = 1.
    base = []
    for _ in range(scenario_count):
        allocation = min(cap,remaining)
        remaining -= allocation
        base.append(round(allocation,12))
    assert abs(remaining)<1e-10
    return np.array(sorted(set(permutations(base))))


def solve(matrix, cap=1.0):
    # Worst-case linear cost over a capped simplex occurs at one of its vertices.
    vtx = vertices(cap, matrix.shape[1])
    costs = matrix @ vtx.T
    na,nv = costs.shape
    primal = linprog(np.r_[np.zeros(na),1.], A_ub=np.c_[costs.T,-np.ones(nv)], b_ub=np.zeros(nv),
                     A_eq=np.r_[np.ones(na),0.][None], b_eq=[1.],
                     bounds=[(0,None)]*na+[(None,None)], method="highs")
    dual = linprog(np.r_[np.zeros(nv),-1.], A_ub=np.c_[-costs,np.ones(na)], b_ub=np.zeros(na),
                   A_eq=np.r_[np.ones(nv),0.][None], b_eq=[1.],
                   bounds=[(0,None)]*nv+[(None,None)], method="highs")
    if not primal.success or not dual.success:
        raise RuntimeError(f"LP failed: primal={primal.message}, dual={dual.message}")
    p, q = primal.x[:-1], dual.x[:-1] @ vtx
    high, low = np.max(p@costs), np.min(matrix@q)
    assert np.min(p)>-1e-9 and np.min(q)>-1e-9 and max(q)<=cap+1e-9
    np.testing.assert_allclose([p.sum(),q.sum()],1,atol=1e-9)
    np.testing.assert_allclose([primal.fun,-dual.fun,p@matrix@q,low],high,atol=1e-9,rtol=0)
    np.testing.assert_allclose((matrix@q)[p>1e-8],low,atol=1e-8,rtol=0)
    pure = costs.max(axis=1).min()
    assert high<=pure+1e-9
    return p,q,high,low,pure


def models(matrix):
    p,q,high,low,pure = solve(matrix)
    actions = np.eye(len(ACTIONS))
    options = dict(average_pure=actions[np.argmin(matrix.mean(axis=1))],
                   minimax_pure=actions[np.argmin(matrix.max(axis=1))],
                   minimax_mixed=p,uniform_lottery=np.ones(len(ACTIONS))/len(ACTIONS))
    return options,q,high,low,pure


def score(p, ce, matrix):
    col = p @ matrix
    mean, worst = col.mean(),col.max()
    revealed = p @ matrix.max(axis=1)
    assert mean <= worst+1e-10 and worst <= revealed+1e-10
    return dict(mean_ce=(p@ce).mean(),mean_regret=mean,worst_regret=worst,observable_regret=revealed)


def main(source,out):
    values,seeds,observations=read_endpoints(source)
    ce=values.mean(axis=2)
    matrix=regrets(ce)
    np.testing.assert_allclose(regrets(ce+np.arange(4)*.1),matrix,atol=1e-12)
    data_rows=[dict(policy=a,scenario=s,mean_ce=ce[i,j],regret=matrix[i,j])
               for i,a in enumerate(ACTIONS) for j,s in enumerate(SCENARIOS)]
    opts,q,high,low,pure=models(matrix)
    p=opts["minimax_mixed"]
    col=p@matrix
    np.testing.assert_allclose(col[q>1e-8],high,atol=1e-9,rtol=0)
    out.mkdir(exist_ok=True,parents=True)
    save(out/"observations.csv",observations)
    save(out/"payoff.csv",data_rows)
    save(out/"equilibrium.csv",[dict(model=k,policy=a,weight=w[i]) for k,w in opts.items()
                                for i,a in enumerate(ACTIONS)])
    save(out/"adversary.csv",[dict(scenario=s,weight=q[j],mixed_regret=col[j],
                                   best_response=bool(abs(col[j]-high)<1e-8)) for j,s in enumerate(SCENARIOS)])
    save(out/"model_scores.csv",[dict(model=k,**score(w,ce,matrix)) for k,w in opts.items()])
    save(out/"scenario_scores.csv",[dict(model=k,scenario=s,expected_ce=(w@ce)[j],regret=(w@matrix)[j])
                                    for k,w in opts.items() for j,s in enumerate(SCENARIOS)])
    save(out/"action_response.csv",[dict(policy=a,cost=(matrix@q)[i],weight=p[i],
                                          best_response=bool(abs((matrix@q)[i]-low)<1e-8)) for i,a in enumerate(ACTIONS)])
    cap_rows=[]
    for cap in np.linspace(.25,1.,31):
        mix,adversary,value,lower,pure_value=solve(matrix,float(cap))
        cap_rows.append(dict(cap=cap,value=value,actual_worst_regret=max(mix@matrix),pure_value=pure_value,
                             **dict(zip(ACTIONS,mix)),**{"q_"+s:b for s,b in zip(SCENARIOS,adversary)}))
    assert np.all(np.diff([r["value"] for r in cap_rows])>=-1e-9)
    np.testing.assert_allclose([cap_rows[0]["value"],cap_rows[-1]["value"]],
                               [matrix.mean(axis=1).min(),high],atol=1e-9)
    save(out/"risk_curve.csv",cap_rows)
    scores,fold_weights,fold_scenarios,fold_payoffs = [],[],[],[]
    for i,j in product(range(5),repeat=2):
        split=dict(mnist_seed=seeds[0][i],fashion_seed=seeds[1][j])
        held=np.column_stack([values[:,k,s] for k,s in enumerate([i,i,j,j])])
        train=np.column_stack([np.delete(values[:,k,:],s,axis=1).mean(axis=1) for k,s in enumerate([i,i,j,j])])
        train_r,eval_r=regrets(train),regrets(held)
        for a,action in enumerate(ACTIONS):
            for k,s in enumerate(SCENARIOS):
                fold_payoffs.append(dict(**split,policy=action,scenario=s,train_ce=train[a,k],heldout_ce=held[a,k],
                                         train_regret=train_r[a,k],heldout_regret=eval_r[a,k]))
        fopts,_,v,_,_=models(train_r)
        for model,w in fopts.items():
            rec=dict(**split,model=model)
            scores.append(dict(**rec,train_worst_regret=np.max(w@train_r),**score(w,held,eval_r)))
            fold_weights.extend(dict(**rec,policy=a,weight=b) for a,b in zip(ACTIONS,w))
            fold_scenarios.extend(dict(**rec,scenario=s,expected_ce=(w@held)[k],regret=(w@eval_r)[k])
                                  for k,s in enumerate(SCENARIOS))
    save(out/"fold_payoffs.csv",fold_payoffs)
    save(out/"fold_scores.csv",scores)
    save(out/"fold_weights.csv",fold_weights)
    save(out/"fold_scenarios.csv",fold_scenarios)
    summary=[]
    # The Cartesian folds overlap. Two aggregation orders answer different deployment questions.
    for model in opts:
        group=[r for r in scores if r["model"]==model]
        assert len(group)==25
        stats={k:np.mean([r[k] for r in group]) for k in ["mean_ce","mean_regret","worst_regret","observable_regret"]}
        by_column=[np.mean([r["regret"] for r in fold_scenarios if r["model"]==model and r["scenario"]==s])
                   for s in SCENARIOS]
        summary.append(dict(model=model,**stats,worst_of_fold_averaged_regrets=max(by_column)))
    save(out/"heldout_summary.csv",summary)
    checks=dict(observations=len(observations),n_actions=len(ACTIONS),n_scenarios=len(SCENARIOS),
                lower_bound=low,upper_bound=high,verified_gap=high-low,observable_game_value=pure,
                empirical_column_shift=True,folds=25,folds_independent=False,
                capped_games=len(cap_rows),model_draw="one pure rule per full trajectory")
    (out/"checks.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT.parent/"phase_budget_20261122")
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    main(args.input,args.output)
