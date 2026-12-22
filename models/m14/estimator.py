"""Bounded CPU LightGBM with validation-only stopping."""
from .backend import threads
import numpy as np
import lightgbm as lgb

SETTINGS = dict(objective='regression', metric='rmse', device_type='cpu',
                num_threads=threads(), num_leaves=31, max_depth=6, min_data_in_leaf=20,
                max_bin=127, learning_rate=0.06, feature_fraction=0.8,
                lambda_l2=1.0, deterministic=True, force_col_wise=True,
                histogram_pool_size=256, verbosity=-1,
                n_estimators=300, early_stopping_rounds=25)


def device():
    return SETTINGS['device_type']


class TunedLGBM:
    def __init__(self, seed):
        self.seed = int(seed)

    def fit(self, x, y, x_val, y_val):
        for data, target in ((x, y), (x_val, y_val)):
            if (np.ndim(data) != 2 or not len(data) or np.shape(target) != (len(data),)
                    or not np.isfinite(data).all() or not np.isfinite(target).all()):
                raise ValueError("Invalid features or targets")
        params = dict(SETTINGS, seed=self.seed, feature_fraction_seed=self.seed,
                      data_random_seed=self.seed)
        rounds = params.pop('n_estimators')
        patience = params.pop('early_stopping_rounds')
        train = lgb.Dataset(np.asarray(x, dtype=np.float64), label=y)
        valid = train.create_valid(np.asarray(x_val, dtype=np.float64), label=y_val)
        log = {}
        self.best = lgb.train(params, train, num_boost_round=rounds,
                              valid_sets=[valid], valid_names=['validation'],
                              callbacks=[lgb.record_evaluation(log),
                                         lgb.early_stopping(patience, verbose=False)])
        curve = list(map(float, log['validation']['rmse']))
        best = int(self.best.best_iteration)
        if not np.isfinite(curve).all() or best != 1 + int(np.argmin(curve)):
            raise ValueError("Invalid validation history")
        self.diagnostics = dict(validation_rmse_by_iteration=curve,
            importance={kind:self.best.feature_importance(kind, iteration=best).tolist()
                        for kind in ('gain','split')},
            selected=dict(lightgbm_version=lgb.__version__, best_iteration=best,
                          trees_used=self.best.num_trees(), validation_rmse=curve[best-1],
                          iterations_evaluated=len(curve), reached_cap=len(curve)==rounds,
                          patience_exhausted=len(curve)-best >= patience))
        return self

    def predict(self, x):
        return self.best.predict(np.asarray(x, dtype=np.float64),
                                 num_iteration=self.best.best_iteration,
                                 num_threads=SETTINGS['num_threads'])
