# Day 043 · ROC-AUC, Precision-Recall Curves, Thresholds and Calibration — Choosing the threshold by business cost
# Run: python example_2.py

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=6000, weights=[0.95, 0.05], n_informative=5, random_state=3)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
scores = RandomForestClassifier(random_state=0).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
COST_FN, COST_FP = 500_000, 5_000           # ₹: a missed fault vs a false alarm
best = None
print(f"{'thr':>5} {'FN':>4} {'FP':>5} {'total cost ₹':>14}")
for t in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
    tn, fp, fn, tp = confusion_matrix(y_te, scores >= t).ravel()
    cost = fn * COST_FN + fp * COST_FP
    best = min(best or (cost, t), (cost, t))
    print(f"{t:>5} {fn:>4} {fp:>5} {cost:>14,}")
print(f"best threshold = {best[1]} (cost ₹{best[0]:,}). The default 0.5 is NOT optimal here!")
