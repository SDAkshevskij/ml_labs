import numpy as np


def _arrays(y, prediction):
    y = np.asarray(y, dtype=float).reshape(-1)
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    if not len(y) or y.shape != prediction.shape:
        raise ValueError("Expected equally sized nonempty target and prediction")
    return y, prediction


def mse(y, prediction):
    y, prediction = _arrays(y, prediction)
    return float(np.mean((y - prediction) ** 2))


def mae(y, prediction):
    y, prediction = _arrays(y, prediction)
    return float(np.mean(np.abs(y - prediction)))


def r2(y, prediction):
    y, prediction = _arrays(y, prediction)
    if len(y) < 2:
        return float("nan")
    variance = np.mean((y - y.mean()) ** 2)
    error = mse(y, prediction)
    return float(1 - error / variance) if variance else float(error == 0)


def mape(y, prediction):
    """Return a fraction, for example 0.1 for ten percent."""
    y, prediction = _arrays(y, prediction)
    denominator = np.maximum(np.abs(y), np.finfo(float).eps)
    return float(np.mean(np.abs(y - prediction) / denominator))
