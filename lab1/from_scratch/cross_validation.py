import numpy as np


def k_fold(size, k=5, shuffle=True, seed=42):
    if not 2 <= k <= size:
        raise ValueError("k must be between 2 and the number of rows")
    rows = np.arange(size)
    shuffled = rows.copy()
    if shuffle:
        np.random.RandomState(seed).shuffle(shuffled)
    for check in np.array_split(shuffled, k):
        yield np.setdiff1d(rows, check), np.sort(check)


def leave_one_out(size):
    return k_fold(size, k=size, shuffle=False)


def cross_val_predict(make_model, X, y, splits):
    y = np.asarray(y, dtype=float)
    predictions = np.empty(len(y))
    seen = np.zeros(len(y), dtype=bool)
    rows = X.iloc if hasattr(X, "iloc") else np.asarray(X)
    for train, check in splits:
        if seen[check].any():
            raise ValueError("Each row must be validated once")
        model = make_model().fit(rows[train], y[train])
        predictions[check] = model.predict(rows[check])
        seen[check] = True
    if not seen.all():
        raise ValueError("Validation splits do not cover all rows")
    return predictions
