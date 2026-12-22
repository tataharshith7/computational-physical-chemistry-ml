import numpy as np
import torch
from sklearn.preprocessing import StandardScaler


def require_xpu():
    if torch is None or not hasattr(torch, 'xpu') or not torch.xpu.is_available():
        raise RuntimeError('Intel XPU unavailable. Check WSL GPU access and the PyTorch XPU wheel.')
    return torch.xpu.get_device_name(0)


CAP = 128


def coefficient_path(A, b, cap):
    """PLS1 via successive covariance directions in original feature coordinates."""
    gram = A.T @ A
    cross = A.T @ b
    eigen = np.linalg.eigvalsh(gram)
    cutoff = eigen[-1] * max(A.shape) * np.finfo(float).eps
    rank = min(len(A)-1, int(np.sum(eigen > cutoff)))
    beta = np.zeros(A.shape[1])
    directions = np.empty((len(beta), 0))
    loads = directions.copy()
    path = []
    for _ in range(min(rank, cap)):
        r = cross - gram @ beta
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(cross):
            break
        # Orthogonalize scores in the training Gram inner product.
        for _ in range(2):
            r -= directions @ (loads.T @ r)
        g = gram @ r
        energy = r @ g
        if energy <= cutoff * (r @ r):
            break
        d = r / np.sqrt(energy)
        directions = np.column_stack((directions, d))
        loads = np.column_stack((loads, g / np.sqrt(energy)))
        beta = beta + d * (d @ cross)
        path.append(beta)
    return rank, path


class TunedPLS:
    def __init__(self, device='xpu:0', cap=CAP):
        if type(cap) is not int or cap < 1:
            raise ValueError('Component limit must be a positive integer')
        self.device, self.cap = device, cap

    def project(self, A, weights):
        dtype = torch.float64 if self.device == 'cpu' else torch.float32
        def tensor(x):
            return torch.as_tensor(x, device=self.device, dtype=dtype)
        return (tensor(A) @ tensor(weights)).cpu().numpy().astype(float) + self.intercept_

    def fit(self, X, y, X_val, y_val):
        if self.device != 'cpu':
            require_xpu()
        self.scaler = StandardScaler()
        A = self.scaler.fit_transform(np.asarray(X, dtype=float))
        V = self.scaler.transform(np.asarray(X_val, dtype=float))
        y, v = np.asarray(y, float), np.asarray(y_val, float)
        if y.shape != (len(A),) or v.shape != (len(V),) or not len(V):
            raise ValueError('Expected one scalar target per row')
        self.intercept_ = float(y.mean())
        rank, path = coefficient_path(A, y-self.intercept_, self.cap)
        if not path:
            raise ValueError('No usable PLS component')
        predictions = self.project(V, np.column_stack(path))
        errors = np.sqrt(np.mean((predictions-v[:, None])**2, axis=0))
        if not np.isfinite(errors).all():
            raise FloatingPointError('Invalid validation RMSE')
        best = int(errors.argmin())
        self.coef_ = path[best]
        self.n_components_ = best+1
        self.diagnostics = dict(training_rank=rank, selected_components=best+1,
                                validation_rmse_by_component_1_based=errors.tolist())
        return self

    def predict(self, X):
        return self.project(self.scaler.transform(np.asarray(X, float)), self.coef_)
