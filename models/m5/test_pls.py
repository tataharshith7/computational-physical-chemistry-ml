import unittest
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from .pls import TunedPLS, torch


class TestPLS(unittest.TestCase):
    def check_path(self, device):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(90, 8))
        X[:, 7] = X[:, 1]
        y = X[:, 0] + rng.normal(size=90)
        X[60:] += 2
        model = TunedPLS(device).fit(X[:60], y[:60], X[60:], y[60:])
        self.assertEqual(model.diagnostics['training_rank'], 7)
        np.testing.assert_allclose(model.scaler.mean_, X[:60].mean(0))
        A = model.scaler.transform(X)
        preds = [PLSRegression(n_components=k, scale=False).fit(A[:60], y[:60])
                 .predict(A[60:]).ravel() for k in range(1, 8)]
        scores = np.sqrt(np.mean((np.array(preds)-y[60:])**2, axis=1))
        np.testing.assert_allclose(model.diagnostics['validation_rmse_by_component_1_based'],
                                   scores, rtol=1e-5)
        self.assertEqual(model.n_components_, scores.argmin()+1)
        np.testing.assert_allclose(model.predict(X[60:]), preds[scores.argmin()], atol=1e-5)

    def test_cpu(self):
        self.check_path('cpu')

    @unittest.skipUnless(torch.xpu.is_available(), 'Intel GPU unavailable')
    def test_xpu(self):
        self.check_path('xpu:0')

    def test_invalid(self):
        with self.assertRaises(ValueError):
            TunedPLS(cap=0)
        with self.assertRaises(ValueError):
            TunedPLS('cpu').fit(np.ones((4, 2)), np.arange(4), [[1, 1]], [0])
