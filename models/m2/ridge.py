"""Ridge with a training-only scaler and validation RMSE selection."""
import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import StandardScaler

ALPHAS = (0.001, 0.01, 0.1, 1., 10., 100., 1000., 10000.)


class TunedRidge:
    def fit(self, X, y, validation_X, validation_y):
        y = np.asarray(y, dtype=float)
        actual = np.asarray(validation_y, dtype=float)
        if y.shape != (len(X),) or actual.shape != (len(validation_X),) or not len(actual):
            raise ValueError("Expected aligned one-dimensional targets")
        self.scaler = StandardScaler()
        train = self.scaler.fit_transform(np.asarray(X, dtype=float))
        val = self.scaler.transform(np.asarray(validation_X, dtype=float))
        self.intercept = float(y.mean())
        # Reuse the sufficient statistics across penalties for this target.
        gram = train.T @ train
        rhs = train.T @ (y - self.intercept)
        best = np.inf
        scores = {}
        for alpha in ALPHAS:
            system = gram.copy()
            system.flat[::len(system)+1] += alpha
            coef = solve(system, rhs, assume_a='pos')
            residual = val @ coef + self.intercept - actual
            rmse = float(np.sqrt(np.mean(residual**2)))
            if not np.isfinite(rmse):
                raise ValueError("Invalid validation error")
            scores[str(alpha)] = rmse
            if rmse < best:
                self.alpha, self.coef, best = alpha, coef, rmse
            if alpha == 10:
                self.fixed_coef = coef
        self.diagnostics = dict(alpha=self.alpha, validation_rmse=scores,
                                grid_boundary=self.alpha in (ALPHAS[0], ALPHAS[-1]))
        return self

    def predict(self, X, *, fixed=False):
        coef = self.fixed_coef if fixed else self.coef
        return self.scaler.transform(np.asarray(X, dtype=float)) @ coef + self.intercept
