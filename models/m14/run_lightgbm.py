"""Run from the project root with python3 -m models.m14.run_lightgbm on Linux/WSL."""
import argparse
import csv
import fcntl
import json
import os
import platform
import threading
from pathlib import Path
from time import perf_counter

from .backend import threads

LIMIT = 14_000_000_000
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = str(threads()) if variable == 'OMP_NUM_THREADS' else '1'

import joblib
import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
import lightgbm

import compare_models
from models.benchmark import digest, evaluate, id_hash, load_bundle, manifests, write_json
from src.config import PROCESSED
from .estimator import SETTINGS, TunedLGBM, device

OUT = compare_models.root / 'results' / 'M14_lightgbm'
BLOCKS = ('composition', 'chemistry', 'physics')


class Memory:
    """One process, one BLAS thread, bounded OpenMP threads. Sample system RAM separately."""
    def sample(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.free = min(self.free, psutil.virtual_memory().available)

    def monitor(self):
        while not self.stop.wait(.02):
            self.sample()

    def __enter__(self):
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.peak, self.free = 0, float('inf')
        self.mode = 'sampled'
        try:
            Path('/proc/self/clear_refs').write_text('5\n')
            self.mode = 'VmHWM'
        except OSError:
            pass
        self.sample()
        self.thread = threading.Thread(target=self.monitor)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.mode == 'VmHWM':
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmHWM:'):
                    self.peak = max(self.peak, int(line.split()[1])*1024)


def inputs(frame, features, molecules):
    with np.load(features, allow_pickle=False) as f:
        ids = pd.Index(f['ids'])
        if not ids.is_unique or len(ids) != len(frame):
            raise ValueError('Wrong descriptor IDs')
        np.testing.assert_array_equal(f['groups'], frame.loc[ids, 'group'].to_numpy())
        X = np.column_stack([f[k] for k in BLOCKS])
    if X.shape != (len(ids), 565) or not np.isfinite(X).all():
        raise ValueError('Expected 565 finite combined descriptors')
    y = pd.read_csv(molecules, usecols=['qm9_id', *compare_models.units]).set_index(
        'qm9_id', verify_integrity=True).loc[ids]
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError('Nonfinite targets')
    return X, y


def run_one(folder, X, y, train, validation, test, target, seed, fingerprint):
    key = dict(target=target, n_train=len(train), seed=seed, split='internal',
               train_hash=id_hash(train), eval_hash=id_hash(test))
    path = folder / 'pipeline.joblib'
    meta = folder / 'checkpoint.json'
    with Memory() as mem:
        if mem.peak > LIMIT:
            raise MemoryError('RSS exceeds budget')
        if not meta.exists():
            train_pos = y.index.get_indexer(train)
            if (train_pos < 0).any():
                raise ValueError('Unknown training ID')
            val_pos = y.index.get_indexer(validation)
            if (val_pos < 0).any():
                raise ValueError('Unknown validation ID')
            start = perf_counter()
            model = TunedLGBM(seed).fit(
                X[train_pos], y.loc[train, target].to_numpy(),
                X[val_pos], y.loc[validation, target].to_numpy())
            if mem.peak > LIMIT:
                raise MemoryError('RSS exceeds budget')
            seconds = perf_counter() - start
            tmp = path.with_suffix('.tmp')
            joblib.dump(dict(model=model, key=key, config=fingerprint), tmp, compress=1)
            os.replace(tmp, path)
            write_json(meta, dict(checkpoint_hash=digest(path), fit_s=seconds,
                                  fit_peak=max(mem.peak, mem.process.memory_info().rss)))
            del model
        info = json.loads(meta.read_text())
        bundle = load_bundle(path, info['checkpoint_hash'])
        if bundle['key'] != key or bundle['config'] != fingerprint:
            raise ValueError('Incompatible checkpoint')
        model = bundle['model']
        pos = y.index.get_indexer(test)
        if (pos < 0).any():
            raise ValueError('Unknown test ID')
        x_test = X[pos]
        truth = y.loc[test, target].to_numpy(dtype=float)
        start = perf_counter()
        pred = model.predict(x_test)
        ms = (perf_counter()-start)*1000/len(test)
        scores = evaluate(truth, pred)
        np.savez_compressed(folder / 'predictions.npz', ids=test, truth=truth, prediction=pred)
    if max(info['fit_peak'], mem.peak) > LIMIT:
        raise MemoryError('RSS exceeds budget')
    row = dict(**key, **scores, fit_s=info['fit_s'], predict_ms_per_molecule=ms,
               checkpoint_hash=info['checkpoint_hash'], peak_gb=max(info['fit_peak'], mem.peak)/1e9)
    write_json(folder / 'diagnostics.json', dict(**model.diagnostics, peak_method=mem.mode,
               min_system_available_gb=mem.free/1e9))
    write_json(folder / 'row.json', row)
    return row


def existing():
    path = OUT / 'metrics.csv'
    rows = {}
    if path.exists():
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != compare_models.fields:
                raise ValueError('Unexpected metric header')
            for row in reader:
                key = (int(row['n_train']), int(row['seed']), row['target'], row['split'])
                if key in rows or not all(row.values()):
                    raise ValueError(f'Duplicate or incomplete row {key}')
                rows[key] = row
    return rows


def run(mode):
    frame, ids, orders = manifests(OUT / 'manifests')
    reference = OUT.parent / compare_models.models[0] / 'manifests/hashes.json'
    if reference.exists() and json.loads(reference.read_text()) != json.loads(
            (OUT / 'manifests/hashes.json').read_text()):
        raise ValueError('Splits differ from M01')
    if mode == 'manifests':
        return
    jobs = [(n,s,t) for n in compare_models.sizes for s in compare_models.seeds
            for t in compare_models.units]
    features, molecules = PROCESSED / 'features.npz', PROCESSED / 'molecules.csv'
    rows = existing()
    missing = [str(p) for p in (features,molecules) if not p.exists()]
    if missing:
        raise FileNotFoundError(', '.join(missing))
    config = OUT / 'config.json'
    write_json(config, dict(features=digest(features), molecules=digest(molecules),
               manifests=digest(OUT / 'manifests/hashes.json'), blocks=BLOCKS,
               solver='lightgbm.train', omp_threads=threads(), settings=SETTINGS, selection='validation RMSE', scale='none', units=compare_models.units,
               device=device(), cpu=platform.processor(), os=platform.system(),
               versions={m.__name__:m.__version__ for m in (np,pd,scipy,sklearn,joblib,psutil,lightgbm)},
               python=platform.python_version(), blas_threads=1, limit_bytes=LIMIT,
               code={p:digest(Path(__file__).parent.parent / p if p == 'benchmark.py' else Path(__file__).with_name(p)) for p in
                     ('run_lightgbm.py','benchmark.py','estimator.py','backend.py')}), frozen=True)
    fingerprint = digest(config)
    X,y = inputs(frame, features, molecules)
    status = {}
    for n,s,t in jobs:
        name = f'{n}/{s}/{t}'
        folder = OUT / 'local' / name
        failure = folder / 'failure.json'
        old = rows.get((n,s,t,'internal'))
        if old:
            if digest(folder / 'pipeline.joblib') != old['checkpoint_hash']:
                raise ValueError(f'Changed checkpoint {name}')
            saved = json.loads((folder / 'row.json').read_text())
            if {k:str(v) for k,v in saved.items()} != old:
                raise ValueError(f'Changed metric {name}')
            status[name] = 'measured'
        else:
            status[name] = 'failed' if failure.exists() else 'missing'
    if mode == 'all' and status['500/42/zpve_kcal_mol'] != 'measured':
        raise RuntimeError('Run pilot first')
    for n,s,t in jobs[:1] if mode == 'pilot' else jobs:
        name = f'{n}/{s}/{t}'
        if status[name] == 'measured':
            continue
        folder = OUT / 'local' / name
        folder.mkdir(parents=True, exist_ok=True)
        failure = folder / 'failure.json'
        try:
            row = run_one(folder, X, y, np.sort(orders[s][:n]), ids['validation'], ids['test'], t, s, fingerprint)
        except Exception as error:
            write_json(failure, dict(error=repr(error)))
            print(name, 'failed', repr(error), flush=True)
            status[name] = 'failed'
            if isinstance(error, MemoryError) or (n,s,t) == jobs[0]:
                break
        else:
            compare_models.record('M14_lightgbm', **row)
            failure.unlink(missing_ok=True)
            status[name] = 'measured'
            print(name, row, flush=True)
    records = []
    with np.load(features, allow_pickle=False) as archive:
        columns = [(block, i) for block in BLOCKS for i in range(archive[block].shape[1])]
    importance = []
    for n, seed, target in jobs:
        key = f'{n}/{seed}/{target}'
        if status[key] == 'measured':
            diag = json.loads((OUT/'local'/key/'diagnostics.json').read_text())
            scores = diag['importance']
            if any(len(scores[k]) != len(columns) for k in ('gain','split')):
                raise ValueError('Incorrect feature count')
            importance.extend((n,seed,target,j,block,i,scores['gain'][j],scores['split'][j])
                              for j,(block,i) in enumerate(columns))
            records.append(dict(n_train=n, seed=seed, target=target, **diag['selected']))
    if records:
        tmp = OUT/'feature_importance.tmp'
        with tmp.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow('n_train seed target column block block_column gain split_count'.split())
            writer.writerows(importance)
        os.replace(tmp, OUT/'feature_importance.csv')
        tmp = OUT/'lightgbm_summary.tmp'
        pd.DataFrame(records).to_csv(tmp, index=False)
        os.replace(tmp, OUT/'lightgbm_summary.csv')
    report = {k:[name for name,v in status.items() if v == k]
              for k in ('measured','failed','missing')}
    write_json(OUT / 'status.json', report)
    print({k:len(v) for k,v in report.items()}, 'internal')
    if (mode == 'all' and report['failed']) or status['500/42/zpve_kcal_mol'] == 'failed':
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['manifests','pilot','all'])
    args = parser.parse_args()
    if args.mode != 'manifests':
        print('Device:', device(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.mode)


if __name__ == '__main__':
    main()

