"""M13 CPU histogram regression with validation-only stopping."""
import numpy as np
import xgboost as xgb

SETTINGS = dict(objective="reg:squarederror", eval_metric="rmse",
                tree_method="hist", device="cpu", n_jobs=2, max_bin=128,
                learning_rate=0.08, max_depth=6, min_child_weight=5,
                subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
                n_estimators=300, early_stopping_rounds=25)


def device():
    return SETTINGS['device']


class TunedXGB:
    def __init__(self, seed):
        self.seed = int(seed)

    def fit(self, x, y, x_val, y_val):
        for data, target in ((x, y), (x_val, y_val)):
            if (np.ndim(data) != 2 or not len(data) or np.shape(target) != (len(data),)
                    or not np.isfinite(data).all() or not np.isfinite(target).all()):
                raise ValueError("Invalid features or targets")
        model = xgb.XGBRegressor(random_state=self.seed, **SETTINGS)
        model.fit(x, y, eval_set=[(x_val, y_val)], verbose=False)
        curve = list(map(float, model.evals_result()['validation_0']['rmse']))
        best = int(model.best_iteration)
        if not np.isfinite(curve).all() or curve[best] != min(curve):
            raise ValueError("Invalid validation curve")
        self.best = model
        self.diagnostics = dict(validation_rmse_by_iteration=curve, selected=dict(
            xgboost_version=xgb.__version__, best_iteration=best,
            trees_used=best+1, validation_rmse=curve[best],
            iterations_evaluated=len(curve), reached_cap=len(curve)==SETTINGS['n_estimators']))
        return self

    def predict(self, x):
        # XGBoost uses a zero-based best iteration and an exclusive upper bound.
        return self.best.predict(x, iteration_range=(0, self.best.best_iteration + 1)).astype(float)
