"""Shared evaluation for trusted, audited external datasets and saved pipelines."""
import json
import fcntl
from time import perf_counter

import numpy as np
import pandas as pd

import compare_models as spec
from models.benchmark import digest, evaluate, id_hash, load_bundle, write_json
from src.config import TABLES


def read_external(folder, blocks, reference=TABLES/'splits_grouped.csv'):
    audit = json.loads((folder/'audit.json').read_text())
    dataset = audit['dataset'].strip()
    if not dataset or dataset.lower() == 'qm9' or not dataset.isprintable():
        raise ValueError('Expected an independent dataset name')
    if audit.get('freeze_scope') != 'per_model':
        raise ValueError('Prepare the common panel first')
    if digest(reference) != audit['split_sha256']:
        raise ValueError('QM9 split changed')
    for name in ('features.npz','molecules.csv','structures.npz'):
        if digest(folder/name) != audit['files'][name]:
            raise ValueError('External file changed: '+name)
    for flag in ('labels_verified', 'features_verified'):
        if audit.get(flag) is not True:
            raise ValueError('Pending audit: ' + flag)
    units = audit['units']
    if not units or any(t not in spec.units or spec.units[t] != u for t,u in units.items()):
        raise ValueError('Missing or incompatible targets/units')
    with np.load(folder/'features.npz', allow_pickle=False) as data:
        ids, groups = data['ids'].astype(str), data['groups'].astype(str)
        X = np.column_stack([data[b] for b in blocks])
    if ids.ndim != 1 or groups.shape != ids.shape or len(ids)<2 or any(
            not x.strip() or x != x.strip() or not x.isprintable() for x in [*ids,*groups]):
        raise ValueError('Invalid external identifiers')
    fingerprint = id_hash(ids, dataset)
    qm9 = pd.read_csv(reference, dtype=str, keep_default_na=False)['group']
    if set(groups).intersection(qm9):
        raise ValueError('External connectivity overlaps QM9')
    if X.shape != (len(ids),565) or not np.isfinite(X).all():
        raise ValueError('Expected 565 finite descriptors')
    labels = pd.read_csv(folder/'molecules.csv', dtype={'id':str}, keep_default_na=False)
    labels = labels.set_index('id',verify_integrity=True)
    if set(labels.index) != set(ids):
        raise ValueError('Label IDs differ from descriptor IDs')
    targets = labels.loc[ids,list(units)].astype(float)
    if not np.isfinite(targets.to_numpy()).all():
        raise ValueError('Invalid external labels')
    return ids, X, targets, fingerprint


def score(runner, key, internal, previous, data, config):
    n,s,t = key
    ids,X,targets,eval_hash = data
    folder = runner.OUT/'local'/str(n)/str(s)/t
    dest = folder/'external'
    path = folder/'pipeline.joblib'
    saved = json.loads((folder/'row.json').read_text())
    if {k:str(v) for k,v in saved.items()} != internal:
        raise ValueError('Internal row mismatch')
    if previous:
        row = json.loads((dest/'row.json').read_text())
        if (row['eval_hash'] != eval_hash or row['checkpoint_hash'] != digest(path)
                or row['checkpoint_hash'] != saved['checkpoint_hash']
                or {k:str(v) for k,v in row.items()} != previous):
            raise ValueError('External row mismatch')
        return
    with runner.Memory() as mem:
        bundle = load_bundle(path,saved['checkpoint_hash'])
        expected = dict(target=t,n_train=n,seed=s,split='internal',
                        train_hash=saved['train_hash'],eval_hash=saved['eval_hash'])
        if bundle['key'] != expected or bundle['config'] != config:
            raise ValueError('Incompatible pipeline')
        truth = targets[t].to_numpy()
        start = perf_counter()
        pred = bundle['model'].predict(X)
        ms = (perf_counter()-start)*1000/len(ids)
        metrics = evaluate(truth,pred)
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/'predictions.npz',ids=ids,truth=truth,prediction=pred)
    if mem.peak > runner.LIMIT:
        raise MemoryError('RSS exceeds budget')
    row = dict(saved, **metrics, split='external', eval_hash=eval_hash,
               predict_ms_per_molecule=ms, peak_gb=mem.peak/1e9)
    write_json(dest/'row.json',row)
    spec.record(runner.OUT.name,**row)


def run(runner, folder, reader=read_external, scorer=score):
    out = runner.OUT
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = runner.existing()
        cfg = digest(out/'config.json')
        for n in spec.sizes:
            for seed in spec.seeds:
                for t in spec.units:
                    item = rows.get((n,seed,t,'internal'))
                    base = out/'local'/str(n)/str(seed)/t
                    if not item or digest(base/'pipeline.joblib') != item['checkpoint_hash']:
                        raise ValueError(f'Complete internal runs first: {n}/{seed}/{t}')
        files = ('audit.json','features.npz','molecules.csv','structures.npz')
        hashes = {p:digest(folder/p) for p in files}
        data = reader(folder,runner.BLOCKS)
        if data[3] != json.loads((folder/'audit.json').read_text())['eval_hash']:
            raise ValueError('External IDs changed')
        report = out/'external'
        report.mkdir(exist_ok=True)
        write_json(report/'manifest.json',dict(inputs=hashes, config=cfg,
                   dataset=json.loads((folder/'audit.json').read_text())['dataset'],
                   eval_hash=data[3], count=len(data[0]),targets=list(data[2])),frozen=True)
        status = dict(measured=[],failed={},missing=[],unavailable_targets=[])
        for n in spec.sizes:
            for s in spec.seeds:
                for t in spec.units:
                    key = n,s,t
                    name = f'{n}/{s}/{t}'
                    internal = rows.get((*key,'internal'))
                    if t not in data[2]:
                        status['unavailable_targets'].append(name)
                    elif not internal:
                        status['missing'].append(name)
                    else:
                        try:
                            scorer(runner,key,internal,rows.get((*key,'external')),data,cfg)
                        except Exception as error:
                            status['failed'][name] = repr(error)
                            if isinstance(error, MemoryError):
                                write_json(report/'status.json',status)
                                raise
                        else:
                            status['measured'].append(name)
        write_json(report/'status.json',status)
        print({k:len(v) for k,v in status.items()})
        if status['failed'] or status['missing']:
            raise SystemExit(1)
