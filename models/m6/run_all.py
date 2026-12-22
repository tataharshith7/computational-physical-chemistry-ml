"""Preflight both datasets, run both evaluations and verify saved metrics."""
from . import run_sgd as r
from . import run_external as ext
from models.benchmark import evaluate, id_hash
import numpy as np


def verify():
    rows = r.existing()
    spec = r.compare_models
    hashes = r.json.loads((r.OUT/'manifests/hashes.json').read_text())
    panel = r.json.loads((r.OUT/'external/manifest.json').read_text())
    count = 0
    for n in spec.sizes:
        for s in spec.seeds:
            for t in spec.units:
                root = r.OUT/'local'/str(n)/str(s)/t
                checkpoint = r.digest(root/'pipeline.joblib')
                for split in ('internal','external'):
                    row = rows[n,s,t,split]
                    internal = split == 'internal'
                    folder = root if internal else root/'external'
                    with np.load(folder/'predictions.npz', allow_pickle=False) as f:
                        h = id_hash(f['ids'], 'QM9' if internal else panel['dataset'].strip())
                        expected = hashes['test']['sha256'] if internal else panel['eval_hash']
                        metrics = evaluate(f['truth'], f['prediction'])
                    if row['checkpoint_hash'] != checkpoint:
                        raise ValueError(f'Changed checkpoint {n}/{s}/{t}')
                    if (row['train_hash'] != hashes[str(s)][str(n)]
                            or h != expected or h != row['eval_hash']
                            or any(not np.isclose(float(row[k]),v,rtol=1e-9,atol=1e-12)
                                   for k,v in metrics.items())):
                        raise ValueError(f"Inconsistent result {n}/{s}/{t}/{split}")
                    count += 1
    if len(rows) != count:
        raise ValueError("Unexpected extra metrics")
    print(f"Verified {count//2} internal and {count//2} external rows")


def main():
    paths = [ext.TABLES/'splits_grouped.csv', r.PROCESSED/'features.npz', r.PROCESSED/'molecules.csv']
    panel = r.PROCESSED/'external'
    paths.extend(panel/name for name in ('audit.json','features.npz','molecules.csv','structures.npz'))
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing benchmark inputs\n" + "\n".join(missing))
    print("Device", r.device(), flush=True)
    if r.torch is not None:
        r.torch.set_num_threads(1)
    r.OUT.mkdir(parents=True,exist_ok=True)
    with (r.OUT/'.lock').open('a') as lock:
        r.fcntl.flock(lock,r.fcntl.LOCK_EX | r.fcntl.LOCK_NB)
        r.run('pilot')
        r.run('all')
    ext.main()
    verify()


if __name__ == '__main__':
    main()
