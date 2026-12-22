"""Check M17 coverage and recompute metrics from saved predictions."""
from itertools import product
from math import isclose, isfinite

import numpy as np
from . import run_resnet as runner


def main():
    spec = runner.compare_models
    rows = runner.existing()
    jobs = list(product(spec.sizes, spec.seeds, spec.units))
    expected = {(*key, split) for key in jobs for split in ('internal', 'external')}
    if set(rows) != expected:
        raise ValueError(f'{len(expected - rows.keys())} missing, {len(rows.keys() - expected)} extra')
    hashes = {}
    for n, seed, target in jobs:
        folder = runner.OUT / 'local' / str(n) / str(seed) / target
        checkpoint = runner.digest(folder / 'pipeline.joblib')
        for split in ('internal', 'external'):
            key = n, seed, target, split
            row = rows[key]
            if checkpoint != row['checkpoint_hash']:
                raise ValueError(f'Checkpoint mismatch {key}')
            for field, group in [('train_hash', (n, seed)), ('eval_hash', split)]:
                if hashes.setdefault(group, row[field]) != row[field]:
                    raise ValueError(f'{field} mismatch {key}')
            if not all(isfinite(float(row[m])) for m in spec.metrics):
                raise ValueError(f'Nonfinite metric {key}')
            base = folder if split == 'internal' else folder / 'external'
            with np.load(base / 'predictions.npz') as data:
                scores = runner.evaluate(data['truth'], data['prediction'])
            for field, value in scores.items():
                if not isclose(float(row[field]), value, abs_tol=1e-12):
                    raise ValueError(f'{field} mismatch {key}')
    print(f'M17 verified {len(jobs)} internal and {len(jobs)} external evaluations')


if __name__ == '__main__':
    main()
