import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import run_lasso as runner
from .lasso import TunedLasso, require_xpu
import numpy as np
import pandas as pd
import torch


class TestLasso(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(180, 12))
        self.X[:, -1] = 1
        self.y = self.X[:, 0] * 3 - self.X[:, 2] + 7

    def check_fit(self, device):
        X, y = self.X, self.y
        model = TunedLasso(device).fit(X[:120], y[:120], X[120:150], y[120:150])
        np.testing.assert_allclose(model.scaler.mean_, X[:120].mean(0))
        np.testing.assert_allclose(model.predict(X[150:]), y[150:], atol=.01)
        self.assertTrue(model.diagnostics['converged'])
        self.assertEqual(model.diagnostics['nonzero'], 2)
        self.assertEqual(model.diagnostics['path'][0]['nonzero'], 0)
        A = model.scaler.transform(X[:120])
        r = y[:120] - model.predict(X[:120])
        np.testing.assert_allclose(A.T @ r / 120, model.diagnostics['alpha'] *
                                   np.sign(model.coef_), atol=2e-4)

    def test_cpu_math(self):
        self.check_fit('cpu')

    @unittest.skipUnless(torch.xpu.is_available(), 'Intel XPU unavailable')
    def test_xpu(self):
        self.check_fit('xpu:0')

    def test_required_device(self):
        with patch.object(torch.xpu, 'is_available', return_value=False):
            with self.assertRaises(RuntimeError):
                require_xpu()

    def test_constant(self):
        y = np.full(180, 2.)
        m = TunedLasso('cpu').fit(self.X[:120], y[:120], self.X[120:], y[120:])
        np.testing.assert_array_equal(m.predict(self.X), y)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = np.arange(180)
            args = (Path(tmp), self.X, pd.DataFrame({'y': self.y}), ids[:120],
                    ids[120:150], ids[150:], 'y', 42, 'config')
            with patch.object(runner, 'TunedLasso', return_value=TunedLasso('cpu')):
                row = runner.run_one(*args)
            with patch.object(TunedLasso, 'fit', side_effect=AssertionError):
                again = runner.run_one(*args)
            self.assertEqual(row['checkpoint_hash'], again['checkpoint_hash'])
            self.assertEqual(row['rmse'], again['rmse'])
