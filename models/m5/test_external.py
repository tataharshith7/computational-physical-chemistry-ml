import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import run_pls as runner
from models import external_eval as ext
import numpy as np
import joblib


class ExternalTest(unittest.TestCase):
    def test_resume_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'results'/'M05_pls'
            t = 'gap_eV'
            folder = out/'local'/'500'/'42'/t
            folder.mkdir(parents=True)
            ref = root/'ref.csv'
            ref.write_text('group\nQM\n')
            (root/'audit.json').write_text(json.dumps(dict(dataset='fixture',units={t:'eV'},
                configs_frozen=True,labels_verified=True,features_verified=True)))
            (root/'molecules.csv').write_text('id,gap_eV\nb,2\na,1\n')
            X = np.random.default_rng(1).normal(size=(8,565))
            np.savez(root/'features.npz',ids=['a','b'],groups=['A','B'],
                     composition=X[:2,:5],chemistry=X[:2,5:10],physics=X[:2,10:])
            (out/'config.json').write_text('{}')
            key = dict(target=t,n_train=500,seed=42,split='internal',train_hash='train',eval_hash='test')
            model = runner.TunedPLS('cpu',cap=2).fit(X[2:],np.arange(6),X[:2],[1,2])
            path = folder/'pipeline.joblib'
            joblib.dump(dict(key=key,config=ext.digest(out/'config.json'),model=model),path)
            row = dict(key,checkpoint_hash=ext.digest(path),**dict.fromkeys(ext.spec.metrics,1))
            ext.write_json(folder/'row.json',row)
            def reader(folder,blocks):
                return ext.read_external(folder,blocks,ref)
            with patch.object(runner,'OUT',out), patch.multiple(ext.spec,root=root,sizes=[500],
                    seeds=[42],units={t:'eV'}):
                ext.spec.record(out.name,**row)
                for _ in range(2):
                    ext.run(runner,root,reader)
                self.assertEqual(len(runner.existing()),2)
                with np.load(folder/'external'/'predictions.npz') as p:
                    np.testing.assert_array_equal(p['truth'],[1,2])
                ref.write_text('group\nA\n')
                with self.assertRaisesRegex(ValueError,'overlaps'):
                    ext.run(runner,root,reader)
