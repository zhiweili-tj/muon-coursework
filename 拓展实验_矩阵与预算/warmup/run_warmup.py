"""Warm-up ablation on two image classification tasks under paired randomness."""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ANYTIME = HERE.parent / 'anytime'
sys.path.insert(0, str(ANYTIME))
from run_anytime import INTERVAL, SEEDS, STEPS, phase, write_csv


def read(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def train(engine, data, spec, seed, dataset, method, warmup, schedule):
    torch.manual_seed(seed)
    model = engine.base.FashionMLP()
    init = engine.base.initial_fingerprint(model)
    opts, _ = engine.build_optimizers(model, method, spec['hidden_lr'], spec['rho'])
    g = torch.Generator().manual_seed(seed+100000)
    digest = hashlib.sha256()
    keys = dict(dataset=dataset, seed=seed, method=method, warmup=warmup)
    points = []
    for step, factor in enumerate(schedule, 1):
        model.train()
        idx, _, _ = engine.one_update(model, opts, data, g, factor)
        digest.update(idx.numpy().tobytes())
        if step % INTERVAL == 0:
            logits, labels, metric = engine.predict(model, data['validation'])
            points.append(dict(**keys, step=step, **metric))
    confusion = np.bincount(10*labels+logits.argmax(1), minlength=100)
    assert confusion.sum() == 6000 and np.isclose(confusion[::11].sum()/6000, points[-1]['accuracy'])
    entries = [dict(**keys, true=i//10, pred=i%10, count=int(c)) for i,c in enumerate(confusion)]
    return points, entries, init, digest.hexdigest()


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    orig = read(ANYTIME/'records/curves.csv')
    archived = {(r['dataset'],int(r['seed']),r['method'],int(r['step'])):float(r['ce']) for r in orig}
    old_checks = {(r['dataset'],int(r['seed']),r['method']):r for r in read(ANYTIME/'records/checks.csv')}
    curves, matrices = [], []
    for dataset, seeds in SEEDS.items():
        out = HERE/dataset
        out.mkdir(exist_ok=True)
        engine, data, specs = phase.load_data(dataset,out)
        orig_schedule = [engine.base.schedule((t-1)/3599) for t in range(1,STEPS+1)]
        short = [min(1,(t-1)/59) if t<=360 else orig_schedule[t-1] for t in range(1,STEPS+1)]
        write_csv(HERE/'schedule.csv', [dict(step=t, original=a, short=b)
                  for t,(a,b) in enumerate(zip(orig_schedule,short),1)])
        for seed in seeds:
            for method in ('adamw','muon'):
                for warmup, schedule in [(360,orig_schedule),(60,short)]:
                    points, entries, init, digest = train(engine,data,specs[method],seed,
                                                          dataset,method,warmup,schedule)
                    key = dataset,seed,method
                    assert init == old_checks[key]['init'] and digest == old_checks[key]['batch_sequence']
                    if warmup == 360:
                        for r in points:
                            assert abs(r['ce'] - archived[(*key,r['step'])]) < 1e-9
                    curves.extend(points)
                    matrices.extend(entries)
            write_csv(HERE/'curves.csv',curves)
            write_csv(HERE/'confusion.csv',matrices)
            print(dataset,seed,'four runs done',flush=True)
    assert len(curves)==1152 and len(matrices)==4800


if __name__=='__main__':
    main()
