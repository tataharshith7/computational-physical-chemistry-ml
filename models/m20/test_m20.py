import os
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from . import run_gcn as r, run_external as ext
from . import backend
from models import benchmark as b
import numpy as np
import pandas as pd


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, M20_DEVICE='cpu', M20_THREADS='1'))
        backend.device.cache_clear()
        self.addCleanup(backend.device.cache_clear)

    def test_early_stop_and_scaling(self):
        x = r.build(pd.Series(['CO','C','CCN']*10),
                    Path(self.enterContext(tempfile.TemporaryDirectory()))/'bad.csv')
        y = np.arange(30.)
        with patch.dict(r.SETTINGS, lr=0., patience=2):
            model = r.GCN(42).fit(x[:20], y[:20], x[20:], y[20:])

        self.assertEqual(model.center, y[:20].mean())
        self.assertEqual(model.diagnostics['selected']['best_epoch'], 1)
        self.assertEqual(len(model.diagnostics['history']), 3)
        pred = model.predict(x[20:])
        self.assertAlmostEqual(np.sqrt(np.mean((pred-y[20:])**2)),
                               model.diagnostics['selected']['validation_rmse'], places=4)

    def test_graphs(self):
        report = Path(self.enterContext(tempfile.TemporaryDirectory()))/'bad.csv'
        with self.assertRaisesRegex(ValueError, '2 invalid'):
            r.build(pd.Series(['C', '', 'C('], index=[3,7,9]), report)
        self.assertEqual(pd.read_csv(report).id.tolist(), [7,9])
        x = r.build(pd.Series(['CCO', 'OCC','C=C','CC']), report)
        from .estimator import Network
        from .graphs import WIDTH
        self.assertAlmostEqual(x[2,0,WIDTH+1], 2/3, places=6)
        self.assertAlmostEqual(x[3,0,WIDTH+1], 1/2, places=6)
        net = Network().eval()
        pred = net(r.torch.from_numpy(x)).detach().numpy()
        np.testing.assert_allclose(pred[0],pred[1],atol=1e-6)
        small = net(r.torch.from_numpy(x[:1,:3,:WIDTH+3])).detach().numpy()
        np.testing.assert_allclose(pred[:1],small,atol=1e-6)

    def test_pipeline(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = root/'results/M20_gcn'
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
            smiles = 'smiles_relaxed' if column == 'qm9_id' else 'smiles'
            pd.DataFrame({column:names, smiles:np.resize(['C','CC','CN','O'], n),**{t:rng.normal(size=n) for t in spec.units}}).to_csv(
                folder/'molecules.csv',index=False)
        np.savez(panel/'structures.npz',ids=external_ids)
        files = {p.name:b.digest(p) for p in panel.iterdir()}
        b.write_json(panel/'audit.json',dict(dataset='fixture',freeze_scope='per_model',
            split_sha256=b.digest(source),files=files,labels_verified=True,features_verified=True,
            units=spec.units,eval_hash=b.id_hash(external_ids,'fixture')))
        r.run('pilot')
        r.run('all')
        ext.main()
        with patch.object(r.GCN,'fit',side_effect=AssertionError('refit')):
            r.run('all')
            ext.main()
        rows = r.existing()
        self.assertEqual(len(rows),10)
        from .verify import main as verify
        verify()
        for t in spec.units:
            key = (len(parts[0]),42,t)
            self.assertEqual(rows[*key,'internal']['checkpoint_hash'],
                             rows[*key,'external']['checkpoint_hash'])
        (panel/'features.npz').write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError,'External file changed'):
            ext.main()


if __name__ == '__main__':
    unittest.main()

