import unittest
import tempfile
import contextlib
import io
from pathlib import Path
from unittest.mock import patch
from models.m2 import run_ridge as runner
from models.benchmark import id_hash, load_bundle
import numpy as np
import pandas as pd


class TestRidge(unittest.TestCase):
    def test_grid(self):
        from sklearn.linear_model import Ridge
        rng = np.random.default_rng(42)
        x = rng.normal(size=(50, 15))
        x[:, 0] = x[:, 1]
        x[:, 2] = 1
        y = x[:, 3] + rng.normal(size=50)
        model = runner.TunedRidge().fit(x[:30],y[:30],x[30:],y[30:])
        z = model.scaler.transform(x)
        scores = {}
        for a in runner.ALPHAS:
            pred = Ridge(alpha=a).fit(z[:30],y[:30]).predict(z[30:])
            scores[a] = np.sqrt(np.mean((pred-y[30:])**2))
            self.assertAlmostEqual(scores[a],model.diagnostics['validation_rmse'][str(a)])
            if a == 10:
                np.testing.assert_allclose(pred,model.predict(x[30:],fixed=True))
        self.assertEqual(model.alpha,min(scores,key=scores.get))

    def test_identity(self):
        self.assertEqual(id_hash([1,2]),id_hash([2,1]))
        with self.assertRaises(ValueError):
            id_hash([1,1])

    def test_resume(self):
        spec = runner.compare_models
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as ctx:
            root = Path(tmp)
            out = root/'results'/spec.models[1]
            out.mkdir(parents=True)
            ctx.enter_context(patch.multiple(spec,root=root,sizes=[12,20],seeds=[42,123]))
            ctx.enter_context(patch.multiple(runner,OUT=out,PROCESSED=root))
            ix = np.arange(30)
            frame = pd.DataFrame(dict(group=ix.astype(str)),index=ix)
            ids = dict(train=ix[:20],test=ix[25:],validation=ix[20:25])
            orders = {s:np.random.default_rng(s).permutation(ids['train']) for s in spec.seeds}
            def setup(folder):
                folder.mkdir(exist_ok=True)
                (folder/'hashes.json').write_text('{}')
                return frame,ids,orders
            ctx.enter_context(patch.object(runner,'manifests',setup))
            rng = np.random.default_rng(20)
            X = rng.normal(size=(30,565))
            np.savez(root/'features.npz',ids=ix,groups=ix.astype(str),
                     composition=X[:,:5], chemistry=X[:,5:531],physics=X[:,531:])
            pd.DataFrame(dict(qm9_id=ix,**{t:X[:,j] for j,t in enumerate(spec.units)})).iloc[::-1].to_csv(root/'molecules.csv',index=False)
            ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
            runner.run('pilot')
            self.assertEqual(len(runner.existing()),1)
            runner.run('all')
            runner.run('all')
            self.assertEqual(len(runner.existing()),20)
            self.assertEqual(len(pd.read_csv(out/'alpha10_comparison.csv')),20)
            self.assertFalse((root/'results'/spec.models[0]).exists())
            row=runner.existing()[12,42,'zpve_kcal_mol','internal']
            path=out/'local/12/42/zpve_kcal_mol/pipeline.joblib'
            model=load_bundle(path,row['checkpoint_hash'])['model']
            np.testing.assert_allclose(model.scaler.mean_,X[orders[42][:12]].mean(axis=0))
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                runner.run('all')

if __name__ == '__main__':
    unittest.main()
