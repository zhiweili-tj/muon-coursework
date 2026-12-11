"""Prepare/execute a new MNIST transfer study; default is a read-only dry run.

No data, Torch, or training kernel is loaded by the default/dry-run entry.
The reused joint-search module is loaded as an isolated module instance;
its training/statistics functions write only the new result directory.
"""
import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/transfer_mnist.json'
METHODS = ('adamw', 'muon')
PHASES = ('smoke', 'development', 'freeze', 'confirm', 'summarize')
TRAIN_FILES = ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz')
TEST_FILES = ('t10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz')


def load_config(path=DEFAULT_CONFIG):
    c = json.loads(Path(path).read_text(encoding='utf-8'))
    # The reused engine has this exact 6-candidate / 2-development / 5-confirm design.
    if c['dataset'] != 'MNIST' or c['budgets'] != {'steps': 3600, 'time': 10.0}:
        raise ValueError('This adapter implements MNIST at 3600 steps / 10 seconds only')
    if len(c['development_seeds']) != 2 or len(c['confirm_seeds']) != 5:
        raise ValueError('Exactly two development and five confirmation seeds are required')
    seeds = [c['smoke_seed'], *c['development_seeds'], *c['confirm_seeds']]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Smoke/development/confirmation seeds must be distinct')
    if c['rho_grid'] != [0.0, .0003] or c['aux_lr'] != .003:
        raise ValueError('This protocol fixes rho=[0,3e-4] and auxiliary LR=.003')
    if c['hidden_lr_grid'] != {'adamw': [.0015, .003, .006], 'muon': [.0025, .005, .01]}:
        raise ValueError('Changing the search grid needs a separate protocol version')
    for m in METHODS:
        if c['reference'][m] != {'hidden_lr': c['hidden_lr_grid'][m][1], 'rho': .0003}:
            raise ValueError('The center/rho3e-4 reference is fixed')
    if (c['validation_count'], c['call_cap'], c['training_seconds_cap'], c['batch_size'],
        c['intraop_threads'], c['interop_threads'], c['dtype']) != (6000, 100, 1200., 128, 2, 1, 'float32'):
        raise ValueError('Unexpected protocol counts, budget, or numerical settings')
    # Results of a new dataset must never be directed into the historical runs.
    destination = (ROOT / c['results_dir']).resolve()
    if not destination.is_relative_to(ROOT.resolve()) or destination == ROOT.resolve():
        raise ValueError('results_dir must be a child of this new plan directory')
    return c


def grid(c, method):
    return [dict(hidden_lr=lr, rho=rho, grid_index=i)
            for i, (lr, rho) in enumerate((lr, rho) for lr in c['hidden_lr_grid'][method] for rho in c['rho_grid'])]


def make_job(c, stage, budget, method, seed, hidden_lr, rho):
    return dict(dataset='MNIST', experiment_id=c['experiment_id'], stage=stage,
                budget=budget, method=method, seed=seed, hidden_lr=hidden_lr, rho=rho,
                aux_lr=c['aux_lr'], run_id=f'mnist_{stage}_{budget}_{method}_s{seed}_h{hidden_lr:g}_rho{rho:g}')


def phase_jobs(c, phase):
    if phase == 'smoke':
        return [make_job(c, phase, b, m, c['smoke_seed'], c['reference'][m]['hidden_lr'], .0003)
                for b in c['budgets'] for m in METHODS]
    if phase == 'development':
        return [make_job(c, phase, b, m, seed, g['hidden_lr'], g['rho'])
                for b in c['budgets'] for m in METHODS for seed in c['development_seeds'] for g in grid(c, m)]
    raise ValueError('Confirmation jobs need the completed validation-only selection')


def planned_matrix(c):
    roles = []
    for b in c['budgets']:
        for m in METHODS:
            for seed in c['confirm_seeds']:
                roles.append(dict(stage='confirm', budget=b, method=m, seed=seed, role='selected',
                                  hidden_lr='validation_selected', rho='validation_selected'))
                roles.append(dict(stage='confirm', budget=b, method=m, seed=seed, role='reference', **c['reference'][m]))
    return dict(status='planned_not_executed', data_read=False, training_started=False,
                planned_smoke_calls=4, planned_development_calls=48,
                confirmation_logical_roles=40, confirmation_unique_calls_min=20,
                confirmation_unique_calls_max=40, planned_training_calls_max=92,
                call_cap=c['call_cap'], training_seconds_cap=c['training_seconds_cap'],
                results_dir=str((ROOT/c['results_dir']).resolve()),
                smoke=phase_jobs(c, 'smoke'), development=phase_jobs(c, 'development'), confirmation_roles=roles)


def stratified_split(labels, seed, count=6000):
    """Use proportional stratification: MNIST is not class-balanced."""
    import numpy as np
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(labels)), test_size=count, stratify=labels, random_state=seed)


def load_data(c, engine, include_test=False):
    import numpy as np
    import torch
    from prepare_mnist import validate_file
    data_dir = (ROOT / c['data_dir']).resolve()
    required = TRAIN_FILES + (TEST_FILES if include_test else ())
    for name in required:
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f'MNIST input missing: {path}. Prepare data separately; this runner never downloads.')
        validate_file(path)  # Official MD5 distinguishes identically named Fashion-MNIST files.
    images = engine.base.read_idx(data_dir / TRAIN_FILES[0])
    labels = engine.base.read_idx(data_dir / TRAIN_FILES[1])
    if images.shape != (60000, 28, 28) or labels.shape != (60000,):
        raise ValueError('Expected official MNIST 60000 train images and labels')
    train, val = stratified_split(labels, c['split_seed'], c['validation_count'])
    split_path = engine.RESULTS / 'split_indices.npz'
    if split_path.exists():
        with np.load(split_path) as stored:
            if not np.array_equal(train, stored['train']) or not np.array_equal(val, stored['validation']):
                raise ValueError('Existing MNIST split differs from this protocol')
    else:
        engine.RESULTS.mkdir(parents=True, exist_ok=True)
        np.savez(split_path, train=train, validation=val)
    x = torch.from_numpy(images.reshape(-1, 784)).float().div_(255)
    y = torch.from_numpy(labels.astype(np.int64))
    data = {'train': (x[train], y[train]), 'validation': (x[val], y[val])}
    metadata = dict(dataset='MNIST', split_seed=c['split_seed'], training_count=len(train),
        validation_count=len(val), official_test_count=10000,
        train_class_counts=np.bincount(labels[train], minlength=10).tolist(),
        validation_class_counts=np.bincount(labels[val], minlength=10).tolist(),
        split_disjoint=not np.intersect1d(train, val).size, normalization='pixel / 255', augmentation=None,
        test_loaded_this_phase=include_test, test_policy=c['test_policy'], data_files_checked=list(required))
    if include_test:
        xt = engine.base.read_idx(data_dir / TEST_FILES[0])
        yt = engine.base.read_idx(data_dir / TEST_FILES[1])
        if xt.shape != (10000, 28, 28) or yt.shape != (10000,):
            raise ValueError('Expected official MNIST 10000 test examples')
        data['test'] = (torch.from_numpy(xt.reshape(-1, 784)).float().div_(255), torch.from_numpy(yt.astype(np.int64)))
        metadata['test_class_counts'] = np.bincount(yt, minlength=10).tolist()
    engine.write_json(engine.RESULTS / 'data_split.json', metadata)
    return data


def load_engine(c):
    path = ROOT.parent / 'next_research_20261114/source/run_joint_search.py'
    spec = importlib.util.spec_from_file_location('_mnist_joint_search_kernel', path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.ROOT = ROOT
    engine.RESULTS = (ROOT / c['results_dir']).resolve()
    engine.GRIDS = c['hidden_lr_grid']
    engine.RHOS = c['rho_grid']
    engine.DEV_SEEDS, engine.CONFIRM_SEEDS = c['development_seeds'], c['confirm_seeds']
    engine.BUDGETS, engine.AUX_LR = c['budgets'], c['aux_lr']
    engine.CALL_CAP, engine.SECONDS_CAP = c['call_cap'], c['training_seconds_cap']
    engine.make_job = lambda stage, budget, method, seed, hidden_lr, rho: make_job(c, stage, budget, method, seed, hidden_lr, rho)
    return engine


def freeze_selection(c, engine):
    rows = [r for r in engine.records() if r['stage'] == 'development' and r['status'] == 'ok']
    expected = {r['run_id'] for r in phase_jobs(c, 'development')}
    if len(rows) != 48 or {r['run_id'] for r in rows} != expected:
        raise ValueError('All 48 MNIST development runs must finish before selection/test access')
    selected, table = engine.select_configuration(rows)
    payload = dict(dataset='MNIST', experiment_id=c['experiment_id'], selected=selected,
        development_seeds=c['development_seeds'], confirm_seeds=c['confirm_seeds'],
        criterion='Two-seed mean final validation CE; exact ties use fixed grid order',
        development_test_accessed=False, client_design_date=c['client_design_date'],
        protocol_config=c)
    path = engine.RESULTS / 'frozen_configs.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != payload:
            raise ValueError('Frozen selection differs; do not overwrite or mix protocols')
    else:
        engine.write_json(path, payload)
    engine.write_csv(engine.RESULTS / 'validation_selection.csv', table)
    return payload


def execute_phase(c, phase, retry_failed=False):
    import platform
    import torch
    engine = load_engine(c)
    torch.set_num_threads(c['intraop_threads'])
    torch.set_num_interop_threads(c['interop_threads'])
    torch.use_deterministic_algorithms(True)
    engine.RESULTS.mkdir(parents=True, exist_ok=True)
    snapshot = engine.RESULTS / 'protocol_config.json'
    if snapshot.exists() and json.loads(snapshot.read_text(encoding='utf-8')) != c:
        raise ValueError('Existing output belongs to a different configuration; use a new protocol directory')
    engine.write_json(snapshot, c)
    # A terminated process can leave unknown work time; do not silently retry it as zero-cost.
    if any(r['status'] == 'started' for r in engine.records()):
        raise RuntimeError('An interrupted attempt has unresolved work time. Review its record before resuming; --retry-failed cannot bypass this.')
    if phase == 'summarize':
        engine.summarize()
        return
    if phase == 'freeze':
        freeze_selection(c, engine)
        return
    if phase == 'confirm':
        frozen = freeze_selection(c, engine)  # Must complete before any test-file read.
        jobs, mapping = engine.confirm_jobs(frozen)
        engine.write_csv(engine.RESULTS / 'confirmation_roles.csv', mapping)
    else:
        jobs = phase_jobs(c, phase)
        if phase == 'development':
            completed = {r['run_id'] for r in engine.records() if r['stage'] == 'smoke' and r['status'] == 'ok'}
            if completed != {r['run_id'] for r in phase_jobs(c, 'smoke')}:
                raise ValueError('Four MNIST smoke runs must pass before development')
    engine.write_json(engine.RESULTS / 'environment.json', dict(dataset='MNIST', model=c['model'],
        python=platform.python_version(), torch=torch.__version__, numpy=engine.np.__version__,
        platform=platform.platform(), intraop=c['intraop_threads'], interop=c['interop_threads'],
        client_design_date=c['client_design_date'], training_kernel=str(Path(engine.__file__).resolve()),
        base_optimizer_kernel=str(Path(engine.old.__file__).resolve()), evaluation_batch_size=64,
        phase=phase, protocol_config=c))
    random.Random(c['shuffle_seeds'][phase]).shuffle(jobs)
    data = load_data(c, engine, include_test=phase == 'confirm')
    engine.execute(jobs, data, retry_failed)
    engine.summarize()
    if phase == 'development':
        freeze_selection(c, engine)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Default: print planned matrix only; no data or training')
    mode.add_argument('--execute', choices=PHASES, help='Explicit later execution: smoke/development/freeze/confirm/summarize')
    parser.add_argument('--retry-failed', action='store_true', help='After diagnosis, retry failed records within the same total caps')
    args = parser.parse_args(argv)
    c = load_config(args.config)
    if not args.execute:
        if args.retry_failed:
            parser.error('--retry-failed requires an explicit --execute phase')
        print(json.dumps(planned_matrix(c), ensure_ascii=False, indent=2))
        return
    execute_phase(c, args.execute, args.retry_failed)


if __name__ == '__main__':
    main()
