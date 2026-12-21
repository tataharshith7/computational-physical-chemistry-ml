"""Validation-tuned Lasso. Checkpoint state is portable NumPy data."""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

RATIOS = (1., .3, .1, .03, .01, .003, .001, .0003, .0001)
TOL = 1e-5
MAX_ITER = 16384
BLOCK = 256


def require_xpu():
    if not hasattr(torch, 'xpu') or not torch.xpu.is_available():
        raise RuntimeError('Intel XPU unavailable. Check WSL GPU access and the PyTorch XPU wheel.')
    return torch.xpu.get_device_name(0)


def gaps(gram, cross, energy, weights, alpha):
    """Dual feasible residual scaling for squared loss divided by 2n."""
    corr = cross[:, None] - gram @ weights
    yr = energy - cross @ weights
    rr = np.maximum(0., yr - (corr * weights).sum(axis=0))
    scale = alpha / np.maximum(alpha, np.abs(corr).max(axis=0))
    primal = .5 * rr + alpha * np.abs(weights).sum(axis=0)
    return np.maximum(0., primal - scale * yr + .5 * scale**2 * rr)


class TunedLasso:
    def __init__(self, device='xpu:0'):
        self.device = device

    @torch.no_grad()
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
        alpha = max(float(np.max(np.abs(cross))), 1e-15) * np.array(RATIOS)
        step = .99 / max(float(np.linalg.eigvalsh(gram)[-1]), 1e-12)
        tensor = lambda a: torch.as_tensor(a, device=self.device, dtype=torch.float32)
        G, threshold = tensor(gram), tensor(step * alpha)
        W = np.zeros((len(cross), len(alpha)))
        iterations = np.zeros(len(alpha), dtype=int)
        tolerance = TOL * max(energy, 1e-15)
        gap = gaps(gram, cross, energy, W, alpha)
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
                new = torch.sign(u) * torch.relu(torch.abs(u) - threshold)
                z = new + (k / (k + 3)) * (new - w)
                w = new
            W[:, active] = w.cpu().numpy()[:, active]
            iterations[active] = start + BLOCK
            gap = gaps(gram, cross, energy, W, alpha)
            if not np.isfinite(gap).all():
                raise FloatingPointError('Nonfinite Lasso dual gap')
        val = tensor(self.scaler.transform(X_val)) @ tensor(W)
        errors = val.cpu().numpy().astype(float) + self.intercept_ - np.asarray(y_val)[:, None]
        rmse = np.sqrt(np.mean(errors**2, axis=0))
        if not np.isfinite(rmse).all():
            raise FloatingPointError('Nonfinite validation RMSE')
        path = [dict(alpha=float(a), validation_rmse=float(r), iterations=int(i),
                     dual_gap=float(g), converged=bool(g <= tolerance),
                     nonzero=int(np.count_nonzero(col)))
                for a, r, i, g, col in zip(alpha, rmse, iterations, gap, W.T)]
        best = int(np.argmin(np.where(gap <= tolerance, rmse, np.inf)))
        if not path[best]['converged']:
            raise RuntimeError('No converged alpha')
        self.coef_ = W[:, best].copy()
        self.diagnostics = dict(**path[best], gap_tolerance=float(tolerance), path=path)
        return self

    @torch.no_grad()
    def predict(self, X):
        A = torch.as_tensor(self.scaler.transform(X), device=self.device, dtype=torch.float32)
        w = torch.as_tensor(self.coef_, device=self.device, dtype=torch.float32)
        return (A @ w).cpu().numpy().astype(float) + self.intercept_
