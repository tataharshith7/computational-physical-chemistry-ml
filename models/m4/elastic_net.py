"""Validation-tuned Elastic Net. Checkpoint state is portable NumPy data."""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

L1_RATIOS = (.1, .5, .9)
RATIOS = (1., .3, .1, .03, .01, .003, .001, .0003, .0001)
TOL = 1e-5
MAX_ITER = 16384
BLOCK = 256


def require_xpu():
    if torch is None or not hasattr(torch, 'xpu') or not torch.xpu.is_available():
        raise RuntimeError('Intel XPU unavailable. Check WSL GPU access and the PyTorch XPU wheel.')
    return torch.xpu.get_device_name(0)


def gaps(gram, cross, weights, l1, l2):
    """Fenchel gap at the residual dual point, evaluated in float64."""
    corr = cross[:, None] - gram @ weights
    soft = np.sign(corr) * np.maximum(np.abs(corr) - l1, 0.)
    # Complete the square to avoid cancellation near the optimum.
    return (.5 / l2 * (soft - l2 * weights)**2 +
            np.maximum(0., l1 * np.abs(weights) - (corr - soft) * weights)).sum(axis=0)


class TunedElasticNet:
    def __init__(self, device='xpu:0'):
        self.device = device

    def fit(self, X, y, X_val, y_val):
        if self.device != 'cpu':
            require_xpu()
        self.scaler = StandardScaler()
        A = self.scaler.fit_transform(np.asarray(X, dtype=float))
        self.intercept_ = float(np.mean(y, dtype=float))
        b = np.asarray(y, dtype=float) - self.intercept_
        n = len(b)
        # Double precision sufficient statistics for reliable stopping on FP32 GPUs.
        gram, cross, energy = A.T @ A / n, A.T @ b / n, b @ b / n
        mix = np.repeat(L1_RATIOS, len(RATIOS))
        l1 = max(float(np.max(np.abs(cross))), 1e-15) * np.tile(RATIOS, len(L1_RATIOS))
        alpha = l1 / mix
        l2 = alpha * (1. - mix)
        step = .99 / max(float(np.linalg.eigvalsh(gram)[-1]), 1e-12)
        def tensor(a):
            return torch.as_tensor(a, device=self.device, dtype=torch.float32)

        shrink = tensor(1. / (1. + step * l2))
        G, threshold = tensor(gram), tensor(step * l1)
        W = np.zeros((len(cross), len(alpha)))
        iterations = np.zeros(len(alpha), dtype=int)
        tolerance = TOL * max(energy, 1e-15)
        gap = gaps(gram, cross, W, l1, l2)
        for start in range(0, MAX_ITER, BLOCK):
            active = np.flatnonzero(gap > tolerance)
            if not len(active):
                break
            # Restart accelerated proximal gradient around a precise CPU gradient.
            # Batch the penalty grid for this single target on the XPU.
            base = tensor(W)
            gradient = tensor(gram @ W - cross[:, None])
            w = z = base
            for k in range(BLOCK):
                u = z - step * (G @ (z - base) + gradient)
                new = torch.sign(u) * torch.relu(abs(u) - threshold) * shrink
                z = new + (k / (k + 3)) * (new - w)
                w = new
            W[:, active] = w.cpu().numpy()[:, active]
            iterations[active] = start + BLOCK
            gap = gaps(gram, cross, W, l1, l2)
            if not np.isfinite(gap).all():
                raise FloatingPointError('Nonfinite Elastic Net dual gap')
        val = tensor(self.scaler.transform(X_val)) @ tensor(W)
        errors = val.cpu().numpy().astype(float) + self.intercept_ - np.asarray(y_val)[:, None]
        rmse = np.sqrt(np.mean(errors**2, axis=0))
        if not np.isfinite(rmse).all():
            raise FloatingPointError('Nonfinite validation RMSE')
        path = [dict(alpha=float(a), l1_ratio=float(m), validation_rmse=float(r), iterations=int(i),
                     dual_gap=float(g), converged=bool(g <= tolerance),
                     nonzero=int(np.count_nonzero(col)))
                for a, m, r, i, g, col in zip(alpha, mix, rmse, iterations, gap, W.T)]
        best = int(np.argmin(np.where(gap <= tolerance, rmse, np.inf)))
        if not path[best]['converged']:
            raise RuntimeError('No converged alpha')
        self.coef_ = W[:, best].copy()
        self.diagnostics = dict(**path[best], gap_tolerance=float(tolerance), path=path)
        return self

    def predict(self, X):
        A = torch.as_tensor(self.scaler.transform(X), device=self.device, dtype=torch.float32)
        w = torch.as_tensor(self.coef_, device=self.device, dtype=torch.float32)
        return (A @ w).cpu().numpy().astype(float) + self.intercept_
