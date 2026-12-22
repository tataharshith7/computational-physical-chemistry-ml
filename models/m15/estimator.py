"""Validation-selected CatBoost regression for numeric QM9 descriptors."""
import numpy as np
from catboost import CatBoostRegressor
from .backend import threads


def device():
    return 'cpu'


SETTINGS = dict(task_type='CPU', thread_count=threads(), depth=6, iterations=300,
                learning_rate=0.08, l2_leaf_reg=3.0, border_count=64,
                loss_function='RMSE', eval_metric='RMSE', early_stopping_rounds=25,
                use_best_model=True, allow_writing_files=False, verbose=False)


class TunedCatBoost:
    def __init__(self, seed):
        self.seed = int(seed)

    def fit(self, X, y, X_val, y_val):
        if np.ptp(y) == 0:
            raise ValueError('Unexpected constant training target')
        self.workers = SETTINGS['thread_count']
        self.best = CatBoostRegressor(random_seed=self.seed, **SETTINGS)
        self.best.fit(X, y, eval_set=(X_val, y_val))
        log = self.best.get_evals_result()
        curve = log['validation']['RMSE']
        iteration = self.best.get_best_iteration()
        if iteration < 0 or self.best.tree_count_ != iteration + 1:
            raise RuntimeError('Unexpected validation selection')
        importance = self.best.get_feature_importance(
            type='PredictionValuesChange', thread_count=self.workers)
        self.diagnostics = dict(
            selected=dict(best_iteration=iteration + 1, validation_rmse=curve[iteration],
                          iterations_evaluated=len(curve), depth=SETTINGS['depth']),
            validation_rmse_by_iteration=curve,
            training_rmse_by_iteration=log['learn']['RMSE'],
            importance=importance.tolist())
        return self

    def predict(self, X):
        return self.best.predict(X, thread_count=self.workers, task_type='CPU')
