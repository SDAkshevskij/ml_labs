import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureMaker(BaseEstimator, TransformerMixin):
    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        return self
    
    
    def transform(self, X):
        X = X.copy()

        if "pti" in self.features:
            income = X["MonthlyIncome"].where(X["MonthlyIncome"] > 0)
            X['pti'] = X["MonthlyLoanPayment"] / income

        return X