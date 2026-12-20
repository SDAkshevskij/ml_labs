import numpy as np


def accuracy(y, pred):
    return np.mean(np.asarray(y) == pred)


def precision(y, pred, pos_label=1):
    positive = np.asarray(pred) == pos_label
    return np.mean(np.asarray(y)[positive] == pos_label) if positive.any() else 0.


def recall(y, pred, pos_label=1):
    return precision(pred, y, pos_label)


def f1(y, pred, pos_label=1):
    p = precision(y, pred, pos_label)
    r = recall(y, pred, pos_label)
    return 2 * p * r / (p + r) if p + r else 0.


def counts(y, scores):
    order = np.argsort(scores)[::-1]
    scores = np.asarray(scores)[order]
    last = np.r_[scores[:-1] != scores[1:], True]
    tp = np.cumsum(np.asarray(y)[order] == 1)[last]
    fp = np.flatnonzero(last) + 1 - tp
    return tp, fp


def roc(y, scores):
    tp, fp = counts(y, scores)
    if not tp[-1] or not fp[-1]:
        raise ValueError("Для ROC нужны оба класса")
    x = np.r_[0, fp / fp[-1]]
    z = np.r_[0, tp / tp[-1]]
    return x, z, np.trapezoid(z, x)


def pr(y, scores):
    tp, fp = counts(y, scores)
    p = np.r_[(tp / (tp + fp))[::-1], 1.]
    r = np.r_[tp[::-1] / tp[-1] if tp[-1] else np.ones(len(tp)), 0.]
    return p, r, np.trapezoid(p[::-1], r[::-1])
