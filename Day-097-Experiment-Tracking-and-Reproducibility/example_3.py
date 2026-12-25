# Day 097 · Experiment Tracking and Reproducibility — MLflow tracking (if installed) with a JSON-lines fallback
# Run: python example_3.py

import json
import os
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

X, y = load_diabetes(return_X_y=True)
try:
    import mlflow
    mlflow.set_tracking_uri("file:./mlruns_demo")
    mlflow.set_experiment("diabetes-ridge")
    for alpha in [0.1, 1.0, 10.0]:
        with mlflow.start_run():
            score = cross_val_score(Ridge(alpha=alpha), X, y, cv=5).mean()
            mlflow.log_param("alpha", alpha); mlflow.log_metric("cv_r2", score)
            print(f"logged alpha={alpha} r2={score:.4f} to MLflow (view with: mlflow ui)")
    import shutil; shutil.rmtree("mlruns_demo", ignore_errors=True)
except ImportError:
    with open("runs.jsonl", "w") as f:
        for alpha in [0.1, 1.0, 10.0]:
            score = cross_val_score(Ridge(alpha=alpha), X, y, cv=5).mean()
            f.write(json.dumps({"alpha": alpha, "cv_r2": round(score, 4)}) + "\n")
    print("MLflow not installed (pip install mlflow). Logged to runs.jsonl instead:")
    print(open("runs.jsonl").read())
    os.remove("runs.jsonl")
