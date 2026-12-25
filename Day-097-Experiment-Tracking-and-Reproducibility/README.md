# Day 097 · Experiment Tracking and Reproducibility

_MLOps and Career_

## "It worked on my laptop last week..."
Track **every** experiment: the code version (git commit), the data version, the hyperparameters, the metrics, the artifacts and the environment.

## Tools
| Tool | What it does |
|------|--------------|
| **MLflow** | tracking, a UI, a model registry (open source) |
| Weights & Biases | tracking, sweeps, reports (cloud) |
| **DVC** | Git for data and models |
| Hydra / YAML configs | configuration management |
| Simple CSV or JSON logs | better than nothing! |

## The reproducibility checklist
- Fix the seeds (Python, NumPy, PyTorch, and `random_state`).
- Pin library versions (`requirements.txt` / `pip freeze`).
- Keep hyperparameters in a **config file**, not scattered through the code.
- Version your data (a hash or DVC).
- Log the git commit for each run.
- `torch.use_deterministic_algorithms(True)` for strict reproducibility on GPUs.

## Examples

### Example 1: A tiny experiment tracker you can use today  ([`example_1.py`](example_1.py))

```python
import hashlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

class Tracker:
    def __init__(self): self.runs = []
    def log(self, **kw): self.runs.append({"time": time.strftime("%H:%M:%S"), **kw})
    def table(self): return pd.DataFrame(self.runs)

X, y = load_wine(return_X_y=True)
data_hash = hashlib.md5(X.tobytes()).hexdigest()[:8]
tracker = Tracker()
for n_estimators in [10, 100]:
    for max_depth in [2, None]:
        params = {"n_estimators": n_estimators, "max_depth": max_depth}
        t = time.perf_counter()
        scores = cross_val_score(RandomForestClassifier(**params, random_state=42), X, y, cv=5)
        tracker.log(**params, cv_mean=round(scores.mean(), 4), cv_std=round(scores.std(), 4), seconds=round(time.perf_counter() - t, 2), data=data_hash)
df = tracker.table().astype({"max_depth": object})
print(df.sort_values("cv_mean", ascending=False).to_string(index=False))
print("\nbest run:", json.dumps(df.loc[df.cv_mean.idxmax()].to_dict(), default=str))
```

### Example 2: Config-driven training and seeding everything  ([`example_2.py`](example_2.py))

```python
import json
import random
import numpy as np
import torch

CONFIG = json.loads("""{"seed": 42, "model": {"hidden": [32, 16], "dropout": 0.1}, "train": {"lr": 0.001, "epochs": 5}}""")

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def build(cfg):
    layers, d = [], 8
    for h in cfg["model"]["hidden"]:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(cfg["model"]["dropout"])]; d = h
    return torch.nn.Sequential(*layers, torch.nn.Linear(d, 1))

results = []
for run in range(2):
    seed_everything(CONFIG["seed"])
    model = build(CONFIG)
    X = torch.randn(100, 8); y = X[:, :1] * 2
    opt = torch.optim.Adam(model.parameters(), CONFIG["train"]["lr"])
    for _ in range(CONFIG["train"]["epochs"]):
        opt.zero_grad(); loss = torch.nn.functional.mse_loss(model(X), y); loss.backward(); opt.step()
    results.append(loss.item())
print("run 1 loss:", results[0], "\nrun 2 loss:", results[1], "\nidentical:", results[0] == results[1])
```

### Example 3: MLflow tracking (if installed) with a JSON-lines fallback  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Install MLflow, log 10 runs, and compare them in `mlflow ui`.
2. Version a dataset with DVC (`dvc init`, `dvc add data.csv`).
3. Make a `config.yaml` and load it with PyYAML to drive a training script.

---

[⬅ Day 096](../Day-096-Serving-Models-as-APIs/README.md) · [🏠 Home](../README.md) · [Day 098 ➡](../Day-098-Monitoring-Models-in-Production-Data-Drift-and-Concept-Drift/README.md)
