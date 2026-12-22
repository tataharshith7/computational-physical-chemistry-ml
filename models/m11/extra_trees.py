"""Single-target extremely randomized trees regression with validation-only model selection."""
from joblib import parallel_backend

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

SETTINGS = dict(leaves=[1, 5], n_estimators=100, max_depth=16,
                max_features="sqrt", bootstrap=False, n_jobs=2, criterion="squared_error")


def device():
    return 'cpu'


class TunedExtraTrees:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y, X_val, y_val):
        X = np.asarray(X, dtype=np.float32)
        X_val = np.asarray(X_val, dtype=np.float32)
        y = np.asarray(y, dtype=float)
        y_val = np.asarray(y_val, dtype=float)
        if (y.shape != (len(X),) or y_val.shape != (len(X_val),)
                or not all(np.isfinite(a).all() for a in (X, X_val, y, y_val))):
            raise ValueError('Expected finite inputs and aligned 1D targets')
        trials = []
        winning = None
        params = {k:v for k,v in SETTINGS.items() if k != "leaves"}
        for leaf in SETTINGS['leaves']:
            tree = ExtraTreesRegressor(**params, min_samples_leaf=leaf, random_state=self.seed)
            with parallel_backend('threading'):
                tree.fit(X, y)
            # Sum predictions in a fixed order for repeatable validation and scoring.
            tree.set_params(n_jobs=1)
            error = float(np.sqrt(np.mean((tree.predict(X_val) - y_val)**2)))
            if not np.isfinite(error):
                raise ValueError('Nonfinite validation RMSE')
            trial = dict(**params, min_samples_leaf=leaf,
                         actual_depth=max(int(t.get_depth()) for t in tree.estimators_), leaf_count=sum(int(t.get_n_leaves()) for t in tree.estimators_),
                         validation_rmse=error)
            trials.append(trial)
            rank = (error, trial['leaf_count'], trial['actual_depth'], -leaf)
            if winning is None or rank < winning:
                winning, selected, self.best = rank, trial, tree
            del tree
        if winning is None:
            raise ValueError('Empty parameter grid')
        self.diagnostics = dict(splitter='random', candidates=trials, selected=selected)
        return self

    def predict(self, X):
        return self.best.predict(X)
