"""Check M20 coverage and saved artifacts without fitting or comparing models."""
import json
from itertools import product
import numpy as np
from . import run_gcn as r


def main():
    spec = r.compare_models
    rows = r.existing()
    out = r.OUT
    hashes = json.loads((out/'manifests/hashes.json').read_text())
    panel = json.loads((out/'external/manifest.json').read_text())
    expected = set(product(spec.sizes, spec.seeds, spec.units, spec.splits))
    if set(rows) != expected:
        raise ValueError(f'{len(expected-rows.keys())} missing, {len(rows.keys()-expected)} unexpected')
    for n, s, t, split in sorted(expected):
        folder = out/'local'/str(n)/str(s)/t
        row = rows[n,s,t,split]
        if split == 'internal':
            if r.digest(folder/'pipeline.joblib') != row['checkpoint_hash']:
                raise ValueError(f'Checkpoint changed at {folder}')
            dataset, fingerprint = 'QM9', hashes['test']['sha256']
        else:
            folder = folder/'external'
            dataset, fingerprint = panel['dataset'], panel['eval_hash']
        if (row['train_hash'] != hashes[str(s)][str(n)] or row['eval_hash'] != fingerprint
                or row['checkpoint_hash'] != rows[n,s,t,'internal']['checkpoint_hash']):
            raise ValueError(f'Inconsistent hashes at {folder}')
        with np.load(folder/'predictions.npz', allow_pickle=False) as data:
            if r.id_hash(data['ids'], dataset) != fingerprint or len(data['ids']) != len(data['truth']):
                raise ValueError(f'Wrong predictions at {folder}')
            for k, v in r.evaluate(data['truth'], data['prediction']).items():
                np.testing.assert_allclose(float(row[k]), v, rtol=1e-9, atol=1e-12)
    print(f'M20 verified {len(rows)} rows and {len(rows)//2} checkpoint pairs')


if __name__ == '__main__':
    main()
