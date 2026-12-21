"""Float64 minimum-norm OLS with an explicit, unpenalized intercept."""
import numpy as np
from scipy.linalg import lstsq
from sklearn.preprocessing import StandardScaler


class OLS:
    def fit(self, X, y):
        self.scaler = StandardScaler()
        z = self.scaler.fit_transform(np.asarray(X, dtype=np.float64))
        design = np.column_stack((np.ones(len(z)), z))
        cutoff = np.finfo(float).eps * max(design.shape)
        weights, _, rank, singular = lstsq(design, y, cond=cutoff, lapack_driver='gelsd')
        self.intercept = float(weights[0])
        self.coef = weights[1:]
        constants = np.flatnonzero(self.scaler.var_ == 0)
        corr = z.T @ z / len(z)
        a, b = np.where(np.triu(np.abs(corr) >= .99, 1))
        self.diagnostics = dict(
            columns=design.shape[1], rank=int(rank), nullity=int(design.shape[1]-rank),
            relative_cutoff=float(cutoff), constant_columns=constants.tolist(),
            retained_condition=float(singular[0]/singular[rank-1]),
            singular_values=singular.tolist(),
            correlated_pairs=[[int(i), int(j), float(corr[i,j])] for i,j in zip(a,b)])
        return self

    def predict(self, X):
        return self.scaler.transform(np.asarray(X, dtype=np.float64)) @ self.coef + self.intercept
