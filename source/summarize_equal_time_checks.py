"""Recompute seed-paired check gains at 1200 steps and at an equal wall-time limit."""
import argparse
import hashlib
from collections import defaultdict
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median, stdev

from scipy.stats import t

from equal_time_checks import DATASETS, METHODS, POLICIES, ROOT, config, design, fixed_limits, read, save
from heldout_check_cost import paired_interval


def verify_batches(raw, prior):
    # Both original tasks draw 128 of 54,000 training rows with replacement.
    # Regenerate each seed once. This also verifies a run that ended before 1200.
    import torch
    groups = defaultdict(list)
    for row in raw:
        groups[row["dataset"],int(row["seed"])].append(row)
    for (dataset,seed), records in groups.items():
        milestones={1,1200} | {int(r["steps"]) for r in records}
        generator=torch.Generator().manual_seed(seed+100000)
        digest=hashlib.sha256()
        prefixes={}
        for step in range(1,max(milestones)+1):
            indices=torch.randint(54000, (128,), generator=generator)
            digest.update(indices.numpy().tobytes())
            if step in milestones:
                prefixes[step]=digest.hexdigest()
        assert all(r["full_batch_hash"]==prefixes[int(r["steps"])] and
                   r["first_batch_hash"]==prefixes[1] for r in records)
        assert all(r["batch_sequence"]==prefixes[1200] for r in prior
                   if (r["dataset"],int(r["seed"]))==(dataset,seed))


def summarize(out, reference_dir):
    raw = read(out/"equal_time_check_runs.csv")
    prior = read(reference_dir/"heldout_check_runs.csv")
    verify_batches(raw, prior)
    limits = fixed_limits(prior)
    seeds, weights = config()
    def index(rows):
        data = {(r["dataset"],r["method"],int(r["seed"]),r["policy"]):r for r in rows}
        assert len(data)==len(rows)==96
        return data
    current, fixed = index(raw), index(prior)
    assert current.keys()==fixed.keys()
    pairs, summaries = [], []
    for ds in DATASETS:
        for block,pos,seed,method,pol in design(ds,seeds[ds]):
            r=current[ds,method,seed,pol]
            assert (int(r["block"]),int(r["position_in_block"]))==(block,pos)
        for method in METHODS:
            group = []
            group_raw = [r for r in raw if r["dataset"]==ds and r["method"]==method]
            limit = limits[ds,method]
            for seed in seeds[ds]:
                new = {p:current[ds,method,seed,p] for p in POLICIES}
                old = {p:fixed[ds,method,seed,p] for p in POLICIES}
                assert len({r["first_batch_hash"] for r in new.values()})==1
                assert len({r["batch_sequence"] for r in old.values()})==1
                assert len({r["initialization"] for r in [*new.values(),*old.values()]})==1
                for p,row in new.items():
                    steps = int(row["steps"])
                    assert row["test_accessed"]=="False" and float(row["limit_seconds"])==limit
                    overshoot = float(row["train_seconds"])-limit
                    assert 0<=overshoot<=float(row["last_step_seconds"])+1e-9
                    assert isclose(overshoot,float(row["overshoot_seconds"]),abs_tol=1e-9)
                    if steps>=1200:
                        assert row["first_1200_batches_hash"]==old[p]["batch_sequence"]
                    else:
                        assert row["first_1200_batches_hash"]==""
                    first_slot={"fixed":121,"early":1,"middle":41,"late":81}[p]
                    count=max(0,min(40,min(120,steps//10)-first_slot+1))
                    assert int(row["decision_events"])==count and int(row["extra_forwards"])==5*count
                    assert int(row["extra_hidden_backward_passes"])==2*count
                item = dict(dataset=ds,method=method,seed=seed,limit_seconds=limit)
                for name,arm in (("fixed1200",old),("equal_time",new)):
                    item[name+"_zero_ce"]=float(arm["fixed"]["validation_ce"])
                    item[name+"_mixed_ce"]=sum(w*float(arm[p]["validation_ce"]) for p,w in weights.items())
                    item[name+"_gain"]=item[name+"_zero_ce"]-item[name+"_mixed_ce"]
                item["change_in_gain"]=item["equal_time_gain"]-item["fixed1200_gain"]
                item["zero_steps"]=int(new["fixed"]["steps"])
                item["mixed_steps"]=sum(w*int(new[p]["steps"]) for p,w in weights.items())
                item["steps_forgone"]=item["zero_steps"]-item["mixed_steps"]
                item["percent_steps_forgone"]=100*item["steps_forgone"]/item["zero_steps"]
                item["min_checks_across_schedules"]=min(int(new[p]["decision_events"]) for p in weights)
                item["max_checks_across_schedules"]=max(int(new[p]["decision_events"]) for p in weights)
                group.append(item)
            for row in group:
                row["equal_time_gain_omitting_this_seed"]=mean(r["equal_time_gain"] for r in group
                                                              if r["seed"]!=row["seed"])
            pairs.extend(group)
            checked = [r for r in group_raw if r["policy"]!="fixed"]
            stats = dict(dataset=ds,method=method,n=len(group),limit_seconds=limit,
                         total_runs=len(group_raw),scheduled_runs=len(checked),
                         schedules_finishing_40=sum(int(r["decision_events"])==40 for r in checked),
                         min_checks=min(int(r["decision_events"]) for r in checked),
                         leave_one_out_min_gain=min(r["equal_time_gain_omitting_this_seed"] for r in group),
                         leave_one_out_max_gain=max(r["equal_time_gain_omitting_this_seed"] for r in group),
                         median_overshoot_s=median(float(r["overshoot_seconds"]) for r in group_raw),
                         max_overshoot_s=max(float(r["overshoot_seconds"]) for r in group_raw),
                         zero_steps=mean(r["zero_steps"] for r in group),
                         mixed_steps=mean(r["mixed_steps"] for r in group),
                         median_percent_steps_forgone=median(r["percent_steps_forgone"] for r in group))
            for key in ("steps_forgone","fixed1200_gain","equal_time_gain","change_in_gain"):
                values=[r[key] for r in group]
                avg,low,high=paired_interval(values)
                stats.update({key:avg,key+"_lo":low,key+"_hi":high,key+"_positive_seeds":sum(x>0 for x in values)})
                if key!="steps_forgone":
                    se=stdev(values)/sqrt(len(values))
                    stats[key+"_p"]=2*t.sf(abs(avg)/se,len(values)-1) if se else float(avg==0)
            summaries.append(stats)
    # Three separate families of four comparisons, one per explicitly named estimand.
    # The equal-time CE gain is the primary comparison. Intervals remain pointwise.
    for key in ("fixed1200_gain","equal_time_gain","change_in_gain"):
        maximum=0.
        for i,row in enumerate(sorted(summaries,key=lambda x:x[key+"_p"])):
            maximum=max(maximum,(4-i)*row[key+"_p"])
            row[key+"_p_holm4"]=min(1.,maximum)
    save(out/"equal_time_check_pairs.csv",pairs)
    save(out/"equal_time_check_summary.csv",summaries)
    for row in summaries:
        print(row)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    parser.add_argument("--reference",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    summarize(args.output,args.reference)
