"""Isolated integration tests. No writes to the real results tree."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import run_all, run_external as ext, run_rff_ridge as r
from .rff_ridge import TunedRFF, SETTINGS
from models import benchmark
from src.train_baselines import split_data
import numpy as np
import pandas as pd


class Tests(unittest.TestCase):
    def test_scaling_and_selection(self):
        x = np.random.default_rng(4).normal(size=(1300, 4))
        x[:,3] = 1
        y = 120 + 9*np.sin(x[:,0]) - 5*x[:,1]
        def fit():
            return TunedRFF(42).fit(x[:1000], y[:1000], x[1000:], y[1000:])
        m = fit()
        np.testing.assert_allclose(m.scaler.mean_, x[:1000].mean(axis=0))
        self.assertEqual(m.mean, y[:1000].mean())
        pred = m.predict(x[1000:])
        self.assertLess(np.sqrt(np.mean((pred-y[1000:])**2)), 2)
        np.testing.assert_array_equal(pred, fit().predict(x[1000:]))
        trials = m.diagnostics['candidates']
        self.assertEqual(len(trials), 8)
        best = min(trials, key=lambda v:v['validation_rmse'])
        self.assertEqual(best, m.diagnostics['selected'])
        self.assertAlmostEqual(best['validation_rmse'], np.mean((pred-y[1000:])**2)**.5)
        self.assertEqual(m.mapper.n_components,best['components'])
        self.assertEqual(m.mapper.gamma,best['gamma'])
        self.assertEqual(m.best.alpha,best['alpha'])
        with patch.dict(SETTINGS, batch=19), patch.object(m.mapper,'fit',side_effect=AssertionError):
            np.testing.assert_allclose(pred,m.predict(x[1000:]))

    def test_external_requires_internal(self):
        r.OUT.mkdir(parents=True)
        (r.OUT/'config.json').write_text('{"device":"cpu"}')
        with self.assertRaisesRegex(ValueError,'Complete internal'):
            ext.main()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.panel = root/'external'
        self.panel.mkdir()
        self.source = root/'splits_grouped.csv'
        spec = r.compare_models
        rng = np.random.default_rng(9)
        for folder,n in [(root,800),(self.panel,8)]:
            ids = np.arange(n) if folder == root else np.array([f'e{i}' for i in range(n)])
            groups = np.array([f'group{i}' for i in ids])
            x = rng.normal(size=(n,565))
            np.savez(folder/'features.npz', ids=ids, groups=groups,
                     composition=x[:,:5], chemistry=x[:,5:500], physics=x[:,500:])
            label = 'qm9_id' if folder == root else 'id'
            df = pd.DataFrame({label:ids, **{t:x[:,i]+i for i,t in enumerate(spec.units)}})
            df.iloc[::-1].to_csv(folder/'molecules.csv',index=False)
            if folder == root:
                parts = split_data(groups,None,'grouped')
                labels = np.empty(n, dtype=object)
                for ix,name in zip(parts,('train','validation','test')):
                    labels[ix] = name
                pd.DataFrame(dict(qm9_id=ids,group=groups,split=labels)).to_csv(self.source,index=False)
        np.savez(self.panel/'structures.npz', ids=ids)
        self.audit = dict(dataset='Synthetic', units=spec.units, freeze_scope='per_model',
                          split_sha256=benchmark.digest(self.source),
                          eval_hash=benchmark.id_hash(ids, 'Synthetic'),
                          files={p.name:benchmark.digest(p) for p in self.panel.iterdir()},
                          labels_verified=True, features_verified=True)
        self.write_audit()
        for p in (patch.object(r,'OUT',root/'results/M08_rff_ridge'), patch.object(r,'PROCESSED',root),
                  patch.object(ext,'TABLES',root), patch.object(spec,'root',root),
                  patch.object(spec,'sizes',[500,len(parts[0])]), patch.object(spec,'seeds',[42,123]),
                  patch.object(r,'manifests',lambda folder: benchmark.manifests(folder,self.source)),
                  patch.dict(SETTINGS, counts=[16,32]), patch.dict(r.os.environ, M08_DEVICE='cpu')):
            p.start()
            self.addCleanup(p.stop)

    def write_audit(self):
        (self.panel/'audit.json').write_text(json.dumps(self.audit))

    def test_both_datasets_and_resume(self):
        with contextlib.redirect_stdout(io.StringIO()):
            run_all.main()
            before = (r.OUT/'metrics.csv').read_bytes()
            run_all.main()
        self.assertEqual(before,(r.OUT/'metrics.csv').read_bytes())
        self.assertEqual(len(r.existing()),40)
        for split in ('internal','external'):
            self.assertEqual(sum(k[-1]==split for k in r.existing()),20)
        p = next(r.OUT.rglob('pipeline.joblib'))
        p.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'checkpoint'):
            run_all.verify()

    def test_wrong_freeze_scope(self):
        self.audit['freeze_scope'] = 'global'
        self.write_audit()
        with self.assertRaisesRegex(ValueError,'common panel'):
            ext.checked_panel(self.panel,r.BLOCKS)

    def test_modified_structures(self):
        (self.panel/'structures.npz').write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError,'structures.npz'):
            ext.checked_panel(self.panel,r.BLOCKS)

    def test_changed_split(self):
        self.source.write_text('changed')
        with self.assertRaisesRegex(ValueError,'split changed'):
            ext.checked_panel(self.panel,r.BLOCKS)

    def test_unverified_panel(self):
        self.audit['labels_verified'] = False
        self.write_audit()
        with self.assertRaisesRegex(ValueError,'audit'):
            ext.checked_panel(self.panel,r.BLOCKS)

    def test_connectivity_leakage(self):
        df = pd.read_csv(self.source)
        df.loc[0,'group'] = 'groupe0'
        df.to_csv(self.source,index=False)
        self.audit['split_sha256'] = benchmark.digest(self.source)
        self.write_audit()
        with self.assertRaisesRegex(ValueError,'overlaps'):
            ext.checked_panel(self.panel,r.BLOCKS)

    def test_missing_target(self):
        self.audit['units'] = dict(list(self.audit['units'].items())[:-1])
        self.write_audit()
        with self.assertRaisesRegex(ValueError,'five targets'):
            ext.checked_panel(self.panel,r.BLOCKS)


if __name__ == '__main__':
    unittest.main()
