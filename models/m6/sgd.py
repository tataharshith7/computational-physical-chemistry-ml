"""Seeded mini-batch least squares with L2 regularization."""
import os
import numpy as np
from sklearn.preprocessing import StandardScaler

try:
    import torch
except ImportError:
    torch = None


def device():
    choice = os.getenv("M06_DEVICE", "auto")
    if choice not in ("cpu", "xpu", "auto"):
        raise ValueError("M06_DEVICE must be auto, cpu or xpu")
    if choice != "cpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if choice == "xpu":
        raise RuntimeError("Requested Intel XPU is unavailable")
    return "cpu"


SETTINGS = dict(batch=256, epochs=100, patience=12, check_every=2,
                rates=[0.01, 0.003], penalties=[0.0001, 0.01])


class TunedSGD:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, x, y, val, truth):
        gpu = device() == "xpu"
        def array(a):
            a = np.ascontiguousarray(a, dtype=np.float32)
            return torch.as_tensor(a, device="xpu") if gpu else a

        self.scaler = StandardScaler().fit(x)
        self.mean = float(np.mean(y))
        self.scale = float(np.std(y)) or 1.0
        X = array(self.scaler.transform(x))
        V = array(self.scaler.transform(val))
        Y = array((y - self.mean) / self.scale)
        Z = array((truth - self.mean) / self.scale)
        cfg = SETTINGS
        best = np.inf
        self.diagnostics = dict(seed=self.seed, candidates=[], device=device())
        for rate in cfg["rates"]:
            for alpha in cfg["penalties"]:
                rng = np.random.default_rng(self.seed)
                w = array(np.zeros(X.shape[1]))
                b = array([0.])
                low, last = np.inf, 0
                log = dict(rate=rate, alpha=alpha, curve=[], stop="epoch_limit")
                self.diagnostics["candidates"].append(log)
                for epoch in range(1, cfg["epochs"]+1):
                    eta = float(rate / np.sqrt(1 + (epoch-1)/20))
                    order = rng.permutation(len(x))
                    if gpu:
                        order = torch.as_tensor(order, device="xpu", dtype=torch.long)
                    for start in range(0, len(x), cfg["batch"]):
                        ix = order[start:start+cfg["batch"]]
                        A = X[ix]
                        err = A @ w + b - Y[ix]
                        # Downweight the last partial batch. Clip extreme updates.
                        grad = A.T @ err / cfg["batch"] + alpha*w
                        norm = (grad*grad).sum() ** 0.5
                        divisor = (norm/5).clamp_min(1.) if gpu else max(1., float(norm)/5)
                        w -= (eta/divisor)*grad
                        b -= eta*err.sum()/cfg["batch"]
                    if epoch % cfg["check_every"]:
                        continue
                    residual = V @ w + b - Z
                    rmse = float((residual*residual).mean().item())**0.5 * self.scale
                    if not np.isfinite(rmse):
                        log["stop"] = "nonfinite"
                        break
                    log["curve"].append(dict(epoch=epoch, eta=eta, validation_rmse=rmse))
                    if rmse < best:
                        best = rmse
                        self.coef = w.cpu().numpy().copy() if gpu else w.copy()
                        self.intercept = float(b.item())
                        self.diagnostics["selected"] = dict(epoch=epoch, rate=rate,
                                                            alpha=alpha, validation_rmse=best)
                    if rmse < low:
                        low, last = rmse, epoch
                    elif epoch-last >= cfg["patience"]:
                        log["stop"] = "patience"
                        break
        if not np.isfinite(best):
            raise FloatingPointError("All SGD candidates failed")
        return self

    def predict(self, x):
        z = self.scaler.transform(x)
        if device() == "xpu":
            a = torch.as_tensor(z, dtype=torch.float32, device="xpu")
            p = (a @ torch.as_tensor(self.coef, device="xpu")).cpu().numpy()
        else:
            p = z @ self.coef
        return (p.astype(float) + self.intercept)*self.scale + self.mean
