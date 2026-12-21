import unittest
import tempfile
import contextlib
import io
from pathlib import Path
from unittest.mock import patch
from models.m1 import run_ols as runner
from models.benchmark import id_hash, load_bundle
import numpy as np
import pandas as pd


class TestOLS(unittest.TestCase):
    def test_rank(self):
        x = np.arange(12.)
        X = np.column_stack([x,2*x,x*0])
        model = runner.OLS().fit(X,3*x+2)
        self.assertEqual(model.diagnostics['rank'],2)
        self.assertEqual(model.diagnostics['nullity'],2)
        self.assertEqual(model.diagnostics['constant_columns'],[2])
        self.assertEqual(len(model.diagnostics['correlated_pairs']),1)
        np.testing.assert_allclose(model.predict(X),3*x+2)

    def test_identity(self):
        self.assertEqual(id_hash([1,2]),id_hash([2,1]))
        with self.assertRaises(ValueError):
            id_hash([1,1])

    def test_resume(self):
        spec = runner.compare_models
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as ctx:
            root = Path(tmp)
            out = root/'results'/spec.models[0]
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
            row=runner.existing()[12,42,'zpve_kcal_mol','internal']
            path=out/'local/12/42/zpve_kcal_mol/pipeline.joblib'
            model=load_bundle(path,row['checkpoint_hash'])['model']
            np.testing.assert_allclose(model.scaler.mean_,X[orders[42][:12]].mean(axis=0))
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                runner.run('all')

if __name__ == '__main__':
    unittest.main()
