"""Paired stopping-time study. Reuse the frozen course MLP, data split and optimizer."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREP = HERE.parents[1] / 'preparation'
sys.path.insert(0, str(PREP / 'phase_budget_20261122/source'))
import train_phase as phase

SEEDS = {'mnist': (187101, 187123, 187153, 187177, 187211, 187237),
         'fashion': (187301, 187333, 187357, 187379, 187411, 187433)}
STEPS = 1200
INTERVAL = 50


def write_csv(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def check_new_seeds():
    # The first training run checked the original archive. The small exported table
    # carries the same distinct seeds into a portable reproduction package.
    with (HERE / 'archived_seeds.csv').open(encoding='utf-8', newline='') as f:
        past = {int(row['seed']) for row in csv.DictReader(f)}
    assert past and all(set(seeds).isdisjoint(past) for seeds in SEEDS.values())


def train(engine, data, spec, dataset, seed, method):
    torch.manual_seed(seed)
    model = engine.base.FashionMLP()
    init = engine.base.initial_fingerprint(model)
    opts, _ = engine.build_optimizers(model, method, spec['hidden_lr'], spec['rho'])
    generator = torch.Generator().manual_seed(seed + 100000)
    digest = hashlib.sha256()
    rows = []
    for step in range(1, STEPS + 1):
        model.train()
        factor = engine.base.schedule((step - 1) / 3599)
        bb, _, _ = engine.one_update(model, opts, data, generator, factor)
        assert len(bb) == 128
        digest.update(bb.numpy().tobytes())
        if step % INTERVAL == 0:
            logits, labels, metric = engine.predict(model, data['validation'])
            p = torch.as_tensor(logits, dtype=torch.float64).softmax(dim=1).numpy()
            assert len(labels) == 6000 and np.allclose(p.sum(axis=1), 1.0)
            brier = (np.square(p).sum(axis=1) - 2 * p[np.arange(len(labels)), labels] + 1).mean()
            assert np.isfinite([metric['ce'], brier, metric['accuracy']]).all()
            rows.append(dict(dataset=dataset, seed=seed, method=method, step=step,
                             ce=metric['ce'], brier=float(brier), accuracy=metric['accuracy']))
    check = dict(dataset=dataset, seed=seed, method=method, init=init,
                 batch_sequence=digest.hexdigest(), steps=STEPS, validation_n=len(labels))
    return rows, check


def main():
    check_new_seeds()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    records = HERE / 'records'
    records.mkdir(exist_ok=True)
    all_rows, checks = [], []
    for dataset, seeds in SEEDS.items():
        out = records / dataset
        out.mkdir(exist_ok=True)
        engine, data, specs = phase.load_data(dataset, out)
        (out / 'frozen_recipe.json').write_text(json.dumps(specs, indent=2), encoding='utf-8')
        for seed in seeds:
            pair_rows, ids = [], []
            for method in ('adamw', 'muon'):
                rows, check = train(engine, data, specs[method], dataset, seed, method)
                pair_rows.extend(rows)
                ids.append(check)
            assert ids[0]['init'] == ids[1]['init']
            assert ids[0]['batch_sequence'] == ids[1]['batch_sequence']
            assert len(pair_rows) == 2 * STEPS // INTERVAL
            write_csv(out / f'pair_{seed}.csv', pair_rows)
            all_rows.extend(pair_rows)
            checks.extend(ids)
            print(dataset, seed, 'pair complete', flush=True)
    write_csv(records / 'curves.csv', all_rows)
    write_csv(records / 'checks.csv', checks)


if __name__ == '__main__':
    main()
