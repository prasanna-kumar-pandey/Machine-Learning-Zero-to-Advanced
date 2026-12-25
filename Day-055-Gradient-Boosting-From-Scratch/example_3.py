# Day 055 · Gradient Boosting (From Scratch) — HistGradientBoosting: fast, with native NaN and categorical support
# Run: python example_3.py

import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=30000, n_features=30, n_informative=12, random_state=0)
X[np.random.default_rng(0).random(X.shape) < 0.05] = np.nan
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
t = time.perf_counter()
hgb = HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=0).fit(X_tr, y_tr)
print(f"HistGradientBoosting: acc={hgb.score(X_te, y_te):.4f} in {time.perf_counter() - t:.1f}s (NaN handled natively)")
X_tr2 = np.nan_to_num(X_tr); X_te2 = np.nan_to_num(X_te)
t = time.perf_counter()
gb = GradientBoostingClassifier(n_estimators=100, random_state=0).fit(X_tr2[:10000], y_tr[:10000])
print(f"GradientBoosting (on a third of the data): acc={gb.score(X_te2, y_te):.4f} in {time.perf_counter() - t:.1f}s")
