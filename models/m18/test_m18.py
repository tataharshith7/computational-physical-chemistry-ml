import os
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from . import run_siren as r, run_external as ext
from . import backend
from models import benchmark as b
import numpy as np
import pandas as pd


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, M18_DEVICE='cpu', M18_THREADS='1'))
        backend.device.cache_clear()
        self.addCleanup(backend.device.cache_clear)

    def test_early_stop_and_scaling(self):
        x = np.arange(120.).reshape(30, 4)
        y = x[:, 0]
        with patch.dict(r.SETTINGS, lr=0., patience=2):
            model = r.SIREN(42).fit(x[:20], y[:20], x[20:], y[20:])
        np.testing.assert_allclose(model.scaler.mean_, x[:20].mean(0))
        self.assertEqual(model.center, y[:20].mean())
        self.assertEqual(model.diagnostics['selected']['best_epoch'], 1)
        self.assertEqual(len(model.diagnostics['history']), 3)
        pred = model.predict(x[20:])
        self.assertAlmostEqual(np.sqrt(np.mean((pred-y[20:])**2)),
                               model.diagnostics['selected']['validation_rmse'], places=4)

    def test_frequency_initialization(self):
        from .estimator import network
        import torch
        with patch.dict(r.SETTINGS, hidden_omega=7.):
            net = network(565)
            for index, limit in [(0,1/565),(2,np.sqrt(6/128)/7),(4,np.sqrt(6/64)/7)]:
                self.assertLessEqual(net[index].weight.detach().abs().max().item(), limit+1e-8)
            x = torch.tensor([0., .1, .5])
            torch.testing.assert_close(net[1](x), torch.sin(30*x))
            torch.testing.assert_close(net[3](x), torch.sin(7*x))

    def test_gradient_tracking(self):
        x = np.random.default_rng(7).normal(size=(40, 6))
        with patch.dict(r.SETTINGS, epochs=3, grad_limit=1e-7):
            model = r.SIREN(42).fit(x[:30], x[:30,0], x[30:], x[30:,0])
        hist = model.diagnostics['history']
        self.assertEqual(model.diagnostics['selected']['clipped_batches'], 3)
        for row in hist:
            self.assertTrue(np.isfinite(row['grad_max']))
            self.assertGreater(row['grad_mean'], 0)
        self.assertAlmostEqual(hist[1]['validation_change'],
                               hist[1]['validation_rmse']-hist[0]['validation_rmse'])

    def test_pipeline(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = root/'results/M18_siren'
        panel = root/'external'
        panel.mkdir()
        rng = np.random.default_rng(8)
        spec = r.compare_models
        groups = np.array([f'g{i}' for i in range(100)])
        ids = np.arange(len(groups))
        parts = b.split_data(groups, None, 'grouped')
        labels = np.empty(len(ids), dtype='U12')
        for label, ix in zip(('train','validation','test'), parts):
            labels[ix] = label
        source = root/'splits_grouped.csv'
        pd.DataFrame(dict(qm9_id=ids, group=groups, split=labels)).to_csv(source,index=False)
        for module, name, val in [
            (spec,'root',root),(spec,'sizes',[500]),(spec,'seeds',[42]),
            (r,'OUT',out),(r,'PROCESSED',root),(ext,'TABLES',root),
            (r,'manifests',lambda folder:b.manifests(folder,source))]:
            self.enterContext(patch.object(module,name,val))
        self.enterContext(patch.dict(r.SETTINGS,epochs=2))
        # Use the real split algorithm on a small pool, mapping the pilot to its size.
        spec.sizes[:] = [len(parts[0])]
        external_ids = np.array(['a','b','c','d'])
        for folder, names, keys, column in [(root,ids[::-1],groups[::-1],'qm9_id'),
                (panel,external_ids,external_ids,'id')]:
            n = len(names)
            np.savez(folder/'features.npz',ids=names,groups=keys,
                     composition=rng.normal(size=(n,5)),chemistry=rng.normal(size=(n,60)),
                     physics=rng.normal(size=(n,500)))
            pd.DataFrame({column:names,**{t:rng.normal(size=n) for t in spec.units}}).to_csv(
                folder/'molecules.csv',index=False)
        np.savez(panel/'structures.npz',ids=external_ids)
        files = {p.name:b.digest(p) for p in panel.iterdir()}
        b.write_json(panel/'audit.json',dict(dataset='fixture',freeze_scope='per_model',
            split_sha256=b.digest(source),files=files,labels_verified=True,features_verified=True,
            units=spec.units,eval_hash=b.id_hash(external_ids,'fixture')))
        r.run('pilot')
        r.run('all')
        ext.main()
        with patch.object(r.SIREN,'fit',side_effect=AssertionError('refit')):
            r.run('all')
            ext.main()
        rows = r.existing()
        self.assertEqual(len(rows),10)
        for t in spec.units:
            key = (len(parts[0]),42,t)
            self.assertEqual(rows[*key,'internal']['checkpoint_hash'],
                             rows[*key,'external']['checkpoint_hash'])
        (panel/'features.npz').write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError,'External file changed'):
            ext.main()


if __name__ == '__main__':
    unittest.main()
