"""Repeat validation-only selection in the two original image tasks.
Run after extraction of simulation.zip. Recompute the supplied four summaries
without torch: python source/repeat_peak_selection.py summarize
Train from scratch: python source/repeat_peak_selection.py train
The default training output is reproduced/peak_selection, separate from the
frozen results. Supply --output when summarizing another training directory.
"""
import argparse
import csv
import itertools
from math import isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'mnist': (861101, 861102, 861103, 861104),
         'fashion': (861111, 861112, 861113, 861114)}
RATES = (.00125, .0025)
BUDGETS = ('steps', 'time')
RAW = 'repeat_peak_selection_runs.csv'
SUMMARY = 'repeat_peak_selection_summary.csv'


def save(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def winner(diff):
    return 'tie' if diff == 0 else (RATES[0] if diff < 0 else RATES[1])


def summarize(directory):
    with (directory / RAW).open(newline='') as f:
        rows = list(csv.DictReader(f))
    by = {(r['dataset'], r['budget'], int(r['seed']), float(r['lr'])): r for r in rows}
    expected = {(ds, b, s, lr) for ds, seeds in SEEDS.items() for s in seeds for b in BUDGETS for lr in RATES}
    assert set(by) == expected and len(rows) == len(expected)
    out = []
    for ds,seeds in SEEDS.items():
        for b in BUDGETS:
            losses, gaps = [[], []], []
            for seed in seeds:
                pair = [by[ds, b, seed, r] for r in RATES]
                assert all(r['test_ce'] == r['test_accuracy'] == '' and r['stage'] == 'development' and r['method'] == 'muon' and float(r['shrink']) == .0003 for r in pair)
                assert all(pair[0][k] == pair[1][k] for k in ('initial_hash','first_batch_hash'))
                if b == 'steps':
                    assert pair[0]['batch_hash'] == pair[1]['batch_hash'] and all(int(p['steps']) == 3600 for p in pair)
                else:
                    assert all(float(p['train_seconds']) >= 10. for p in pair)
                x,y = [float(r['validation_ce']) for r in pair]
                assert isfinite(x) and isfinite(y)
                losses[0].append(x); losses[1].append(y); gaps.append(x-y)
            two = [winner(mean(g)) for g in itertools.combinations(gaps, 2)]
            out.append(dict(dataset=ds, budget=b, n_seeds=len(seeds), small_mean_ce=mean(losses[0]),
                            large_mean_ce=mean(losses[1]), small_minus_large=mean(gaps),
                            selected_lr=winner(mean(gaps)), single_small=sum(g<0 for g in gaps),
                            single_large=sum(g>0 for g in gaps), single_tie=gaps.count(0.),
                            two_seed_small=two.count(RATES[0]), two_seed_large=two.count(RATES[1]),
                            two_seed_tie=two.count('tie')))
    save(directory / SUMMARY, out)
    return out


def train(directory):
    import torch
    import image_lr_boundary as protocol
    from fetch_image_inputs import verify
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    directory.mkdir(exist_ok=True, parents=True)
    if (directory / RAW).exists():
        raise FileExistsError('Use an empty directory for a new, complete serial run.')
    with (ROOT / 'results/image_boundary_inputs.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if row['filename'].startswith('train-'):
                verify(protocol.DATA[row['dataset']][0] / row['filename'], row)
    rows = []
    for ds,seeds in SEEDS.items():
        data = protocol.read_data(ds, include_test=False)
        # All measured models restart. Warm the same optimizer kernels before timing.
        for method, (lr, _) in protocol.RATES.items():
            torch.manual_seed(717)
            model = protocol.original.base.FashionMLP()
            opts,_ = protocol.original.build_optimizers(model,method,lr,protocol.SHRINK)
            rng = torch.Generator().manual_seed(718)
            for _ in range(8):
                protocol.original.one_update(model, opts, data, rng, 1.)
        for i, seed in enumerate(seeds):
            # Each peak goes first twice within each task and budget.
            for b in BUDGETS[::1 if i%2 == 0 else -1]:
                order = (i + (b == 'time')) % 2
                for lr in RATES[::1 if order == 0 else -1]:
                    r = protocol.run(ds, 'development', b, seed, 'muon', lr, data)
                    r['serial_order'] = len(rows) + 1
                    rows.append(r); save(directory / RAW, rows)
                    print(ds,b,seed,lr,r['steps'],round(r['validation_ce'],6),flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['train','summarize'])
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    directory = args.output or (ROOT / ('results' if args.action == 'summarize' else 'reproduced/peak_selection'))
    if args.action == 'train':
        train(directory)
    for row in summarize(directory):
        print(row)
