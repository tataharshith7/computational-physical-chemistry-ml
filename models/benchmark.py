"""Shared benchmark IDs and evaluation. Use IDs to align descriptor or graph rows."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import compare_models as spec
from src.config import TABLES
from src.train_baselines import metrics, split_data


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def id_hash(ids, dataset='QM9'):
    names = {f'{dataset}/{i}' for i in ids}
    if len(names) != len(ids) or not names:
        raise ValueError('Expected nonempty unique IDs')
    return hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest()


def write_json(path, value, frozen=False):
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if frozen and path.exists():
        if path.read_text() != data:
            raise ValueError(f'Frozen file mismatch: {path}')
        return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(data)
    os.replace(tmp, path)


def manifests(folder, source=TABLES / 'splits_grouped.csv'):
    """Each size takes the first n IDs of a seed order, then sorts numerically."""
    frame = pd.read_csv(source, keep_default_na=False).set_index('qm9_id', verify_integrity=True)
    if (frame.group == '').any() or frame.groupby('group').split.nunique().max() != 1:
        raise ValueError('Missing group or connectivity leakage')
    groups = frame.group.to_numpy()
    partitions = split_data(groups, None, 'grouped')
    ids = {}
    for label, ix in zip(('train', 'validation', 'test'), partitions):
        if not np.array_equal(ix, np.flatnonzero(frame.split.to_numpy() == label)):
            raise ValueError(f'Unexpected baseline partition: {label}')
        ids[label] = np.sort(frame.index.to_numpy()[ix])
    if len(ids['train']) != max(spec.sizes):
        raise ValueError('Wrong training pool size')
    folder.mkdir(parents=True, exist_ok=True)
    summary = {k: dict(count=len(v), sha256=id_hash(v)) for k, v in ids.items()}
    orders = {}
    for seed in spec.seeds:
        order = np.random.default_rng(seed).permutation(ids['train'])
        orders[seed] = order
        summary[str(seed)] = {str(n): id_hash(order[:n]) for n in spec.sizes}
    write_json(folder / 'hashes.json', summary, frozen=True)
    write_json(folder / 'ids.json', dict(validation=ids['validation'].tolist(),
               test=ids['test'].tolist(), orders={str(k): v.tolist() for k,v in orders.items()}),
               frozen=True)
    return frame, ids, orders


def evaluate(y, predictions):
    if y.shape != predictions.shape or y.ndim != 1 or len(y) < 2:
        raise ValueError('Expected matching full evaluation vectors')
    result = metrics(y, predictions)
    if not np.isfinite(list(result.values())).all():
        raise ValueError('Nonfinite scores')
    return {k: float(v) for k, v in result.items()}


def load_bundle(path, expected_hash):
    """Load only trusted local checkpoints, including for a future audited evaluation."""
    import joblib
    if digest(path) != expected_hash:
        raise ValueError(f'Checkpoint mismatch: {path}')
    return joblib.load(path)
