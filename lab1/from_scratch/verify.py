import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize
from sklearn import metrics as reference_metrics
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression as SklearnLR, Ridge
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.preprocessing import MinMaxScaler as SklearnMinMax, StandardScaler as SklearnStandard

from from_scratch.cross_validation import cross_val_predict, k_fold, leave_one_out
from from_scratch.linear_regression import LinearRegression
from from_scratch.metrics import mae, mape, mse, r2
from from_scratch.scalers import MinMaxScaler, StandardScaler


def main():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(120, 4)) * [1, 50, 0.1, 5]
    raw[:, -1] = 3
    for ours, reference in ((StandardScaler, SklearnStandard), (MinMaxScaler, SklearnMinMax)):
        assert_allclose(ours().fit_transform(raw), reference().fit_transform(raw), atol=1e-12)

    X = StandardScaler().fit_transform(raw)
    y = 12 + X @ [3, -2, 0.4, 0] + rng.normal(0, 0.1, len(X))
    prediction = SklearnLR().fit(X, y).predict(X)
    for ours, reference in (
        (mse, reference_metrics.mean_squared_error),
        (mae, reference_metrics.mean_absolute_error),
        (r2, reference_metrics.r2_score),
        (mape, reference_metrics.mean_absolute_percentage_error),
    ):
        for target, predicted in ((y, prediction), ([0, 0], [1, 2]), ([-1, 0, 2], [0, 0, 1])):
            assert_allclose(ours(target, predicted), reference(target, predicted))
        print(f"{ours.__name__}: {ours(y, prediction):.8f}")

    for method, tolerance in (("analytical", 1e-10), ("gd", 1e-6), ("sgd", 3e-3)):
        model = LinearRegression(method=method, batch_size=8).fit(X, y)
        assert_allclose(model.predict(X), prediction, atol=tolerance, rtol=0)
        print(f"{method}: MSE {mse(y, model.predict(X)):.8f}")

    for make_splits, reference in ((k_fold, KFold(5, shuffle=True, random_state=42)),
                                   (leave_one_out, LeaveOneOut())):
        for ours, expected in zip(make_splits(len(X)), reference.split(X), strict=True):
            for actual, ref in zip(ours, expected):
                assert_array_equal(actual, ref)
        pred = cross_val_predict(LinearRegression, X, y, make_splits(len(X)))
        print(f"{make_splits.__name__}: MSE {mse(y, pred):.8f}")

    for name, options, reference in (
        ("L1", {"l1": 0.2}, Lasso(alpha=0.2, tol=1e-12)),
        ("L2", {"l2": 0.3}, Ridge(alpha=len(y) * 0.3)),
        ("L1+L2", {"l1": 0.2, "l2": 0.3}, ElasticNet(alpha=0.5, l1_ratio=0.4, tol=1e-12)),
    ):
        ours = LinearRegression(method="gd", **options).fit(X, y)
        ref = reference.fit(X, y)
        assert_allclose(ours.predict(X), ref.predict(X), atol=1e-6, rtol=0)
        if name == "L2":
            analytical = LinearRegression(**options).fit(X, y)
            assert_allclose(analytical.predict(X), ref.predict(X), atol=1e-10)
        print(f"{name}: совпало со sklearn")

    for p in (1.5, 3.0, 4.0):
        weight = 0.2

        def objective(coef):
            return mse(y, y.mean() + X @ coef) / 2 + weight * (np.abs(coef) ** p).sum() / p

        def gradient(coef):
            residual = y.mean() + X @ coef - y
            return X.T @ residual / len(y) + weight * np.sign(coef) * np.abs(coef) ** (p - 1)

        result = minimize(objective, np.zeros(X.shape[1]), jac=gradient,
                          method="BFGS", options={"gtol": 1e-7})
        model = LinearRegression(method="gd", lp=weight, p=p).fit(X, y)
        assert result.success
        assert_allclose(objective(model.coef_), result.fun, atol=1e-9, rtol=0)
        print(f"Lp p={p:g}: совпало с численным минимумом SciPy")


if __name__ == "__main__":
    main()
