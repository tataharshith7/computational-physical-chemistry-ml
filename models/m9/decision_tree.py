"""Single-target CART regression with validation-only model selection."""
from itertools import product

import numpy as np
from sklearn.tree import DecisionTreeRegressor

SETTINGS = dict(depths=[10, 20], leaves=[1, 5])


def device():
    return 'cpu'


class TunedTree:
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
        for depth, leaf in product(SETTINGS['depths'], SETTINGS['leaves']):
            tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf,
                                         random_state=self.seed, criterion='squared_error')
            tree.fit(X, y)
            error = float(np.sqrt(np.mean((tree.predict(X_val) - y_val)**2)))
            if not np.isfinite(error):
                raise ValueError('Nonfinite validation RMSE')
            trial = dict(max_depth=depth, min_samples_leaf=leaf,
                         actual_depth=int(tree.get_depth()), leaf_count=int(tree.get_n_leaves()),
                         validation_rmse=error)
            trials.append(trial)
            rank = (error, trial['leaf_count'], trial['actual_depth'], depth, -leaf)
            if winning is None or rank < winning:
                winning, selected, self.best = rank, trial, tree
            del tree
        if winning is None:
            raise ValueError('Empty parameter grid')
        self.diagnostics = dict(candidates=trials, selected=selected)
        return self

    def predict(self, X):
        return self.best.predict(X)
