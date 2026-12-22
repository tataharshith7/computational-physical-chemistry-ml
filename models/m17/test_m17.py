import os
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from . import run_resnet as r, run_external as ext
from . import backend
from models import benchmark as b
import numpy as np
import pandas as pd


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, M17_DEVICE='cpu', M17_THREADS='1'))
        backend.device.cache_clear()
        self.addCleanup(backend.device.cache_clear)

    def test_early_stop_and_scaling(self):
        x = np.arange(120.).reshape(30, 4)
        y = x[:, 0]
        with patch.dict(r.SETTINGS, lr=0., patience=2):
            model = r.ResNet(42).fit(x[:20], y[:20], x[20:], y[20:])
        np.testing.assert_allclose(model.scaler.mean_, x[:20].mean(0))
        self.assertEqual(model.center, y[:20].mean())
        self.assertEqual(model.diagnostics['selected']['best_epoch'], 1)
        self.assertEqual(len(model.diagnostics['history']), 3)
        pred = model.predict(x[20:])
        self.assertAlmostEqual(np.sqrt(np.mean((pred-y[20:])**2)),
                               model.diagnostics['selected']['validation_rmse'], places=4)

    def test_budget_and_skip(self):
        import torch
        from .estimator import network, ResidualBlock
        net = network(565)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 80763)
        blocks = [m for m in net if isinstance(m, ResidualBlock)]
        self.assertEqual(len(blocks), 2)
        for block in blocks:
            with torch.no_grad():
                for p in block.parameters():
                    p.zero_()
            x = torch.randn(3, 106, requires_grad=True)
            out = block(x)
            torch.testing.assert_close(out, x)
            out.sum().backward()
            torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_pipeline(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = root/'results/M17_resnet'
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
        with patch.object(r.ResNet,'fit',side_effect=AssertionError('refit')):
            r.run('all')
            ext.main()
        from . import verify
        verify.main()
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

