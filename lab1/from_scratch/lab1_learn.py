import argparse
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from from_scratch.cross_validation import cross_val_predict, k_fold
from from_scratch.linear_regression import LinearRegression
from from_scratch.metrics import mae, mape, mse, r2
from from_scratch.preprocessor import Preprocessor


LAB = Path(__file__).resolve().parents[1]
FOLDS = 5
SEEDS = (0, 1, 2)


def make_pipeline():
    return Pipeline([("preprocessor", Preprocessor()), ("model", LinearRegression())])


def train(path):
    raw = pd.read_csv(path)
    data = (
        raw.loc[raw["RiskScore"].between(0, 100)]
        .dropna().drop_duplicates().reset_index(drop=True)
    )
    X = data.drop(columns="RiskScore")
    y = data["RiskScore"].to_numpy()
    scores = []
    for seed in SEEDS:
        folds = k_fold(len(y), k=FOLDS, seed=seed)
        prediction = cross_val_predict(make_pipeline, X, y, folds)
        scores.append([metric(y, prediction) for metric in (mse, mae, r2, mape)])

    metrics = dict(zip(("cv_mse", "cv_mae", "cv_r2", "cv_mape"), np.mean(scores, axis=0)))
    metrics.update({f"cv_mse_seed_{seed}": values[0] for seed, values in zip(SEEDS, scores)})
    start = perf_counter()
    pipeline = make_pipeline().fit(X, y)
    metrics["training_seconds"] = perf_counter() - start
    params = {
        "raw_rows": len(raw), "train_rows": len(X), "cv_folds": FOLDS,
        "cv_seeds": ",".join(map(str, SEEDS)),
        "n_features": pipeline.named_steps["model"].n_features_in_,
    }
    return pipeline, X, params, metrics


def log_to_mlflow(pipeline, X, params, metrics, uri):
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("lab1")
    with mlflow.start_run(run_name="two_branch_linear_from_scratch") as run:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
        mlflow.set_tag("git_commit", commit)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        sample = X.iloc[:1]
        model = mlflow.sklearn.log_model(
            pipeline, name="model", code_paths=[str(LAB / "from_scratch")],
            signature=infer_signature(sample, pipeline.predict(sample)),
            serialization_format="cloudpickle",
        )
    print(f"Run: {run.info.run_id}\nModel: {model.model_uri}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()
    pipeline, X, params, metrics = train(LAB / "train.csv")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
    if not args.no_mlflow:
        log_to_mlflow(pipeline, X, params, metrics, args.tracking_uri)


if __name__ == "__main__":
    main()
