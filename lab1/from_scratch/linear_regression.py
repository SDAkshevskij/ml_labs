import numpy as np

from sklearn.base import BaseEstimator, RegressorMixin


class LinearRegression(RegressorMixin, BaseEstimator):
    """Fit least squares with optional penalties on coefficients only.

    The loss is half the MSE plus l1*sum(|w|), l2*sum(w**2)/2,
    and lp*sum(|w|**p)/p. Use GD or SGD for L1 and general Lp.
    """

    def __init__(self, method="analytical", l1=0.0, l2=0.0, lp=0.0, p=2.0,
                 learning_rate=0.1, epochs=1000, batch_size=1, seed=42, tol=1e-10):
        self.method = method
        self.l1 = l1
        self.l2 = l2
        self.lp = lp
        self.p = p
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2 or not (X.shape[0] and X.shape[1]) or len(X) != len(y):
            raise ValueError("Expected a feature matrix and one target per row")
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("Training data must be finite")
        if self.method not in {"analytical", "gd", "sgd"}:
            raise ValueError("method must be analytical, gd, or sgd")
        penalties = np.array([self.l1, self.l2, self.lp], dtype=float)
        if not np.isfinite(penalties).all() or np.any(penalties < 0):
            raise ValueError("Penalty weights must be finite and nonnegative")
        if not np.isfinite(self.p) or self.p < 1:
            raise ValueError("p must be finite and at least 1")

        x_mean, y_mean = X.mean(axis=0), y.mean()
        features, target = X - x_mean, y - y_mean
        l1 = self.l1 + (self.lp if self.p == 1 else 0)
        l2 = self.l2 + (self.lp if self.p == 2 else 0)
        lp = self.lp if self.p not in (1, 2) else 0

        if self.method == "analytical":
            if l1 or lp:
                raise ValueError("Choose gd or sgd for L1 or general Lp")
            if l2:
                features = np.vstack([features, np.sqrt(len(X) * l2) * np.eye(X.shape[1])])
                target = np.r_[target, np.zeros(X.shape[1])]
            cutoff = max(features.shape) * np.finfo(float).eps
            weights = np.linalg.lstsq(features, target, rcond=cutoff)[0]
        else:
            weights = self._iterate(features, target, l1, l2, lp)

        self.coef_ = weights
        self.intercept_ = float(y_mean - x_mean @ weights)
        self.n_features_in_ = X.shape[1]
        return self

    def _iterate(self, X, y, l1, l2, lp):
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if self.epochs < 1 or self.batch_size < 1 or self.tol < 0:
            raise ValueError("epochs and batch_size must be positive, tol nonnegative")

        def update(weights, features, target, step):
            gradient = features.T @ (features @ weights - target) / len(features)
            gradient += l2 * weights
            if lp:
                gradient += lp * np.sign(weights) * np.abs(weights) ** (self.p - 1)
            candidate = weights - step * gradient
            return np.sign(candidate) * np.maximum(np.abs(candidate) - step * l1, 0)

        def loss(weights):
            value = np.mean((X @ weights - y) ** 2) / 2
            value += l1 * np.abs(weights).sum() + l2 * (weights @ weights) / 2
            if lp:
                value += lp * (np.abs(weights) ** self.p).sum() / self.p
            return value

        weights = np.zeros(X.shape[1])
        rate = self.learning_rate
        if self.method == "sgd":
            rng = np.random.default_rng(self.seed)
            for epoch in range(self.epochs):
                order = rng.permutation(len(y))
                step = rate / (1 + epoch / 10)
                for start in range(0, len(y), self.batch_size):
                    batch = order[start:start + self.batch_size]
                    weights = update(weights, X[batch], y[batch], step)
                if not np.isfinite(weights).all():
                    raise ValueError("SGD diverged. Reduce learning_rate or scale the inputs")
            return weights

        value = loss(weights)
        for _ in range(self.epochs):
            candidate = update(weights, X, y, rate)
            next_value = loss(candidate)
            while not np.isfinite(next_value) or next_value > value + 1e-15 * (1 + value):
                rate /= 2
                if rate < np.finfo(float).eps:
                    raise ValueError("GD could not find a step. Scale the inputs")
                candidate = update(weights, X, y, rate)
                next_value = loss(candidate)
            change = np.max(np.abs(candidate - weights))
            weights, value = candidate, next_value
            if change <= self.tol:
                break
        return weights

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("Fit the regression before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Feature matrix has the wrong number of columns")
        return X @ self.coef_ + self.intercept_
