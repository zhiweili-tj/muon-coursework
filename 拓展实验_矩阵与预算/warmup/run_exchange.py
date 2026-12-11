"""Compare an exact permutation of the original rates using its recorded control."""
import math

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from run_warmup import ANYTIME, HERE, SEEDS, STEPS, phase, read, train, write_csv


def summarize(points):
    orig = pd.read_csv(HERE/'curves.csv').query('warmup == 360').assign(schedule='original')
    permutation = pd.DataFrame(points).assign(schedule='exchanged')
    frame = pd.concat([orig, permutation],ignore_index=True)
    assert len(frame)==1152
    seed_rows, estimates = [], []
    for name, rows in [('uniform',frame),('fixed',frame[frame.step==1200])]:
        means=rows.groupby(['dataset','seed','schedule','method']).ce.mean().unstack()
        gap=(means.muon-means.adamw).unstack()
        gap['change']=gap.exchanged-gap.original
        seed_rows.append(gap.assign(horizon=name).reset_index())
        for dataset, block in gap.groupby(level='dataset'):
            assert len(block)==6
            for contrast in ['original','exchanged','change']:
                vals=block[contrast]
                mean=vals.mean()
                half=t.ppf(.975,5)*vals.std()/np.sqrt(6)
                estimates.append(dict(dataset=dataset,horizon=name,contrast=contrast,
                                      mean=mean,low=mean-half,high=mean+half,n=len(vals)))
    pd.concat(seed_rows).to_csv(HERE/'exchange_paired.csv', index=False)
    write_csv(HERE/'exchange_effects.csv',estimates)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checks={(r['dataset'],int(r['seed']),r['method']):r for r in read(ANYTIME/'records/checks.csv')}
    points=[]
    for dataset,seeds in SEEDS.items():
        engine,data,specs=phase.load_data(dataset,HERE/dataset)
        original=[engine.base.schedule((s-1)/3599) for s in range(1,STEPS+1)]
        changed=original.copy()
        changed[30:90],changed[270:330]=original[270:330],original[30:90]
        assert sorted(original)==sorted(changed)
        assert math.fsum(original)==math.fsum(changed)
        assert sum(a!=b for a,b in zip(original,changed))==120
        for method in ['adamw','muon']:
            rho=specs[method]['rho']
            # log1p + fsum verifies the same nominal shrinkage for every decayed matrix group.
            assert math.fsum(math.log1p(-rho*f) for f in original)==math.fsum(math.log1p(-rho*f) for f in changed)
        for seed in seeds:
            for method in ['adamw','muon']:
                curve,_,init,digest=train(engine,data,specs[method],seed,dataset,method,'exchange',changed)
                anchor=checks[dataset,seed,method]
                assert init==anchor['init'] and digest==anchor['batch_sequence']
                for r in curve:
                    r.pop('warmup')
                points.extend(curve)
            write_csv(HERE/'exchange_curves.csv',points)
            print(dataset,seed,'pair done',flush=True)
    summarize(points)


if __name__=='__main__':
    main()
