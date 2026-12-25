# Day 057 · LightGBM and CatBoost — Comparing the boosting libraries
# Run: python example_2.py

import time
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

X, y = make_classification(n_samples=20000, n_features=40, n_informative=15, random_state=0)
models = {"sklearn HistGB": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0),
          "XGBoost": xgb.XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, tree_method="hist", random_state=0),
          "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, verbose=-1, random_state=0)}
try:
    from catboost import CatBoostClassifier
    models["CatBoost"] = CatBoostClassifier(iterations=300, learning_rate=0.1, verbose=0, random_seed=0)
except ImportError:
    print("(CatBoost not installed: pip install catboost)")
for name, m in models.items():
    t = time.perf_counter()
    acc = cross_val_score(m, X, y, cv=3).mean()
    print(f"{name:<15} accuracy={acc:.4f}  time={time.perf_counter() - t:.1f}s")
