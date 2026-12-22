"""Primal linear SVR with a fixed validation grid and training-only scaling."""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

SETTINGS = dict(C=[0.01, 0.1], epsilon=[0.01, 0.1],
                loss='squared_epsilon_insensitive', dual=False,
                tol=1e-4, max_iter=5000)


def device():
    return 'cpu'


class TunedSVR:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, x, y, xv, yv):
        self.best = None
        self.scaler = StandardScaler()
        x = self.scaler.fit_transform(x)
        xv = self.scaler.transform(xv)
        self.mean = float(np.mean(y))
        self.scale = float(np.std(y)) or 1.0
        z = (y - self.mean) / self.scale
        options = SETTINGS.copy()
        costs, widths = options.pop('C'), options.pop('epsilon')
        trials = []
        best_score = np.inf
        for cost in costs:
            for width in widths:
                model = LinearSVR(C=cost, epsilon=width, random_state=self.seed, **options)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', ConvergenceWarning)
                    model.fit(x, z)
                iterations = int(model.n_iter_)
                ok = iterations < model.max_iter and not any(
                    issubclass(w.category, ConvergenceWarning) for w in caught)
                trial = dict(C=cost, epsilon=width, iterations=iterations,
                             converged=ok, warnings=[str(w.message) for w in caught])
                trials.append(trial)
                if not ok:
                    continue
                pred = self.mean + self.scale * model.predict(xv)
                score = float(np.sqrt(np.mean((yv - pred)**2)))
                if not np.isfinite(score):
                    raise ValueError('Invalid validation RMSE')
                trial['validation_rmse'] = score
                if score < best_score:
                    best_score = score
                    self.best = model
                    winner = trial
        if self.best is None:
            raise RuntimeError(f'No LinearSVR candidate converged: {trials}')
        self.diagnostics = dict(selected=winner, candidates=trials,
                                target_mean=self.mean, target_scale=self.scale)
        return self

    def predict(self, x):
        return self.mean + self.scale * self.best.predict(self.scaler.transform(x))
