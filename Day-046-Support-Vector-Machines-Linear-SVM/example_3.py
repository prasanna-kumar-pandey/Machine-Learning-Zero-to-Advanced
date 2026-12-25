# Day 046 · Support Vector Machines (Linear SVM) — LinearSVC on high-dimensional data and SVR
# Run: python example_3.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVR

X, y = load_digits(return_X_y=True)
print("LinearSVC on digits:", cross_val_score(make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=5000)), X, y, cv=5).mean().round(4))
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 5, 100)).reshape(-1, 1); t = np.sin(x).ravel() + rng.normal(0, 0.1, 100)
for eps in [0.01, 0.1, 0.5]:
    m = SVR(kernel="rbf", C=10, epsilon=eps).fit(x, t)
    print(f"SVR epsilon={eps:<5} support vectors={len(m.support_):<3} R²={m.score(x, t):.3f}  (a wider tube needs fewer SVs)")
