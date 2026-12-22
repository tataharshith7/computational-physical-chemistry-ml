"""Select boosting length using the benchmark's fixed validation partition."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

SETTINGS = dict(loss="squared_error", learning_rate=0.1, max_iter=150,
                max_leaf_nodes=15, min_samples_leaf=20, max_bins=128,
                l2_regularization=1.0, early_stopping=False)


def device():
    return 'cpu'


class TunedHGB:
    def __init__(self, seed):
        self.seed = int(seed)

    def fit(self, x, y, x_val, y_val):
        y_val = np.asarray(y_val, dtype=float)
        if y_val.shape != (len(x_val),) or not len(y_val) or not np.isfinite(y_val).all():
            raise ValueError("Invalid validation targets")
        params = dict(SETTINGS, random_state=self.seed)
        with threadpool_limits(limits=2, user_api="openmp"):
            model = HistGradientBoostingRegressor(**params).fit(x, y)
            curve = [float(np.sqrt(np.mean((y_val - p)**2)))
                     for p in model.staged_predict(x_val)]
            if not np.isfinite(curve).all():
                raise ValueError("Nonfinite validation RMSE")
            best = int(np.argmin(curve)) + 1
            # Keep a compact estimator using only public sklearn methods.
            if best < model.n_iter_:
                params['max_iter'] = best
                model = HistGradientBoostingRegressor(**params).fit(x, y)
            error = float(np.sqrt(np.mean((y_val - model.predict(x_val))**2)))
            if not np.isclose(error, curve[best-1], rtol=1e-9, atol=1e-12):
                raise RuntimeError("Selected stage could not be reproduced")
        self.best = model
        self.diagnostics = dict(validation_rmse_by_iteration=curve, selected=dict(
            best_iteration=best, validation_rmse=error, max_leaf_nodes=model.max_leaf_nodes,
            iterations_evaluated=len(curve), reached_cap=best == len(curve)))
        return self

    def predict(self, x):
        with threadpool_limits(limits=2, user_api="openmp"):
            return self.best.predict(x)
