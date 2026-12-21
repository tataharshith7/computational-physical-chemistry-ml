import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import run_elastic_net as runner
from .elastic_net import TunedElasticNet, require_xpu
import numpy as np
import pandas as pd
from .elastic_net import torch
from sklearn.linear_model import ElasticNet


class TestElasticNet(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(180, 12))
        self.X[:, -1] = 1
        self.y = self.X[:, 0] * 3 - self.X[:, 2] + 7

    def check_fit(self, device):
        X, y = self.X, self.y
        model = TunedElasticNet(device).fit(X[:120], y[:120], X[120:150], y[120:150])
        np.testing.assert_allclose(model.scaler.mean_, X[:120].mean(0))
        np.testing.assert_allclose(model.predict(X[150:]), y[150:], atol=.01)
        self.assertTrue(model.diagnostics['converged'])
        d = model.diagnostics
        self.assertEqual(len(d['path']), 27)
        self.assertEqual(d['validation_rmse'], min(p['validation_rmse']
                         for p in d['path'] if p['converged']))
        A = model.scaler.transform(X)
        ref = ElasticNet(alpha=d['alpha'], l1_ratio=d['l1_ratio'], tol=1e-11,
                         max_iter=50000).fit(A[:120], y[:120])
        np.testing.assert_allclose(model.predict(X[150:]), ref.predict(A[150:]), atol=.001)
        for item in d['path']:
            if item['iterations'] == 0:
                self.assertEqual(item['nonzero'], 0)
            if item['converged']:
                ref.set_params(alpha=item['alpha'], l1_ratio=item['l1_ratio'])
                ref.fit(A[:120], y[:120])
                error = ref.predict(A[120:150]) - y[120:150]
                self.assertAlmostEqual(item['validation_rmse'], np.sqrt(np.mean(error**2)), delta=.001)

    def test_cpu_math(self):
        self.check_fit('cpu')

    @unittest.skipUnless(hasattr(torch, 'xpu') and torch.xpu.is_available(), 'Intel XPU unavailable')
    def test_xpu(self):
        self.check_fit('xpu:0')

    def test_required_device(self):
        with patch('models.m4.elastic_net.torch', None):
            with self.assertRaises(RuntimeError):
                require_xpu()

    def test_constant(self):
        y = np.full(180, 2.)
        m = TunedElasticNet('cpu').fit(self.X[:120], y[:120], self.X[120:], y[120:])
        np.testing.assert_array_equal(m.predict(self.X), y)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = np.arange(180)
            args = (Path(tmp), self.X, pd.DataFrame({'y': self.y}), ids[:120],
                    ids[120:150], ids[150:], 'y', 42, 'config')
            with patch.object(runner, 'TunedElasticNet', return_value=TunedElasticNet('cpu')):
                row = runner.run_one(*args)
            with patch.object(TunedElasticNet, 'fit', side_effect=AssertionError):
                again = runner.run_one(*args)
            self.assertEqual(row['checkpoint_hash'], again['checkpoint_hash'])
            self.assertEqual(row['rmse'], again['rmse'])
