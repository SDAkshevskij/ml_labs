import numpy as np


class StandardScaler:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.offset_ = X.mean(axis=0)
        scale = X.std(axis=0)
        self.scale_ = np.where(scale == 0, 1, scale)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.offset_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class MinMaxScaler(StandardScaler):
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.offset_ = X.min(axis=0)
        scale = X.max(axis=0) - self.offset_
        self.scale_ = np.where(scale == 0, 1, scale)
        return self
