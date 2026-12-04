import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class BinsDiscretizer(TransformerMixin, BaseEstimator):
    def __init__(self, cols, n_bins=10):
        self.cols = cols
        self.n_bins = n_bins

    
    def fit(self, X, y=None):
        quantiles = np.arange(1, self.n_bins) / self.n_bins

        self.edges_ = {}
        for col in self.cols:
            inner_edges = X[col].quantile(quantiles).dropna().unique()
            self.edges_[col] = np.r_[-np.inf, inner_edges, np.inf]

        return self

    def transform(self, X):
        X = X.copy()

        for col in self.cols:
            X[f"{col}_bin"] = pd.cut(X[col], bins=self.edges_[col])

        return X