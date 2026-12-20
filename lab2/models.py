import numpy as np
from scipy.special import expit
from sklearn.base import clone
from sklearn.tree import DecisionTreeRegressor

from metrics import accuracy


class Bagging:
    def __init__(self, estimator, n_estimators=30, max_samples=1., max_features=1., random_state=42):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.random_state)
        n, m = X.shape
        self.models = []
        total = np.zeros((n, 2))
        votes = np.zeros(n)

        for _ in range(self.n_estimators):
            rows = rng.choice(n, max(1, int(n * self.max_samples)))
            cols = rng.choice(m, max(1, int(m * self.max_features)), replace=False)
            tree = clone(self.estimator).set_params(random_state=int(rng.integers(2**31)))
            tree.fit(X[np.ix_(rows, cols)], y[rows])
            self.models.append((tree, cols))

            oob = np.setdiff1d(np.arange(n), rows)
            if oob.size:
                total[np.ix_(oob, tree.classes_)] += tree.predict_proba(X[np.ix_(oob, cols)])
                votes[oob] += 1

        mask = votes > 0
        self.oob_decision_function_ = np.full((n, 2), np.nan)
        self.oob_decision_function_[mask] = total[mask] / votes[mask, None]
        self.oob_score_ = accuracy(y[mask], total[mask].argmax(axis=1)) if mask.any() else np.nan
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        total = np.zeros((len(X), 2))
        for tree, cols in self.models:
            total[:, tree.classes_] += tree.predict_proba(X[:, cols])
        return total / len(self.models)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


class Boosting:
    def __init__(self, n_estimators=100, learning_rate=.2, max_depth=3, subsample=.8,
                 patience=10, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y, X_val, y_val):
        y_val = np.asarray(y_val)
        X, y = np.asarray(X), np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.random_state)
        p = np.clip(y.mean(), 1e-12, 1 - 1e-12)
        self.start = np.log(p / (1 - p))
        train = np.full(len(y), self.start)
        val = np.full(len(y_val), self.start)
        self.trees, self.train_loss, self.val_loss = [], [], []
        best_loss = np.inf

        for i in range(self.n_estimators):
            antigradient = y - expit(train)
            rows = rng.choice(len(y), max(1, int(len(y) * self.subsample)), replace=False)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state + i)
            tree.fit(X[rows], antigradient[rows])
            self.trees.append(tree)
            train += self.learning_rate * tree.predict(X)
            val += self.learning_rate * tree.predict(X_val)
            self.train_loss.append(np.mean(np.logaddexp(0, train) - y * train))
            self.val_loss.append(np.mean(np.logaddexp(0, val) - y_val * val))
            if self.val_loss[-1] < best_loss:
                best_loss = self.val_loss[-1]
                best = i + 1
            if i + 1 - best >= self.patience:
                break

        self.trees = self.trees[:best]
        return self

    def predict_proba(self, X):
        score = np.full(len(X), self.start)
        for tree in self.trees:
            score += self.learning_rate * tree.predict(X)
        p = expit(score)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
