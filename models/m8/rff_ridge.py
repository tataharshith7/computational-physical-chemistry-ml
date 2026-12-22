"""Training-only standardization and seeded random Fourier ridge regression."""
import os
import numpy as np
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SETTINGS = dict(counts=[256, 512], gamma_factors=[0.1, 0.5],
                alphas=[0.001, 0.1], batch=2048)


def device():
    choice = os.environ.get("M08_DEVICE", "auto").lower()
    if choice == "cpu":
        return "cpu"
    if choice not in ("auto", "xpu"):
        raise ValueError("M08_DEVICE must be auto, cpu or xpu")
    try:
        import torch
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return f"xpu:0 {torch.xpu.get_device_name(0)} torch={torch.__version__}"
    except (ImportError, OSError, RuntimeError):
        if choice == "xpu":
            raise
    if choice == "xpu":
        raise RuntimeError("Intel XPU unavailable")
    return "cpu"


class TunedRFF:
    def __init__(self, seed):
        self.seed = seed
        self.backend = device()

    def _map(self, mapper, x):
        """Keep the full design on host and only one projection batch on XPU."""
        z = np.empty((len(x), mapper.n_components), dtype=np.float64)
        accelerated = self.backend != "cpu"
        if accelerated:
            import torch
            weights = torch.as_tensor(mapper.random_weights_, device="xpu:0", dtype=torch.float32)
            bias = torch.as_tensor(mapper.random_offset_, device="xpu:0", dtype=torch.float32)
            norm = (2.0 / mapper.n_components)**0.5
        step = SETTINGS["batch"]
        for i in range(0, len(x), step):
            sl = slice(i, i + step)
            a = self.scaler.transform(x[sl])
            if accelerated:
                batch = torch.as_tensor(a, device="xpu:0", dtype=torch.float32)
                z[sl] = (((batch @ weights) + bias).cos() * norm).cpu().numpy()
            else:
                z[sl] = mapper.transform(a)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite Fourier features")
        return z

    def fit(self, x, y, xv, yv):
        self.scaler = StandardScaler().fit(x)
        self.mean = float(np.mean(y))
        self.scale = float(np.std(y)) or 1.0
        target = (y - self.mean) / self.scale
        active = int(np.count_nonzero(self.scaler.var_))
        trials = []
        winner = None
        # RBFSampler with numerical gamma only needs the input dimension.
        sample = self.scaler.transform(x[:1])
        for factor in SETTINGS["gamma_factors"]:
            gamma = factor / max(active, 1)
            for count in SETTINGS["counts"]:
                mapper = RBFSampler(gamma=gamma, n_components=count,
                                    random_state=self.seed).fit(sample)
                train = self._map(mapper, x)
                valid = self._map(mapper, xv)
                for alpha in SETTINGS["alphas"]:
                    ridge = Ridge(alpha=alpha, solver="cholesky").fit(train, target)
                    prediction = self.mean + self.scale * ridge.predict(valid)
                    rmse = float(np.sqrt(np.mean((prediction - yv)**2)))
                    if not np.isfinite(rmse):
                        raise ValueError("Nonfinite validation RMSE")
                    trial = dict(gamma=gamma, components=count, alpha=alpha,
                                 validation_rmse=rmse)
                    trials.append(trial)
                    if winner is None or rmse < winner["validation_rmse"]:
                        winner = trial
                        self.mapper, self.best = mapper, ridge
                del train, valid
        self.diagnostics = dict(selected=winner, candidates=trials, seed=self.seed,
                                active_features=active, device=self.backend)
        return self

    def predict(self, x):
        return self.mean + self.scale * self.best.predict(self._map(self.mapper, x))
