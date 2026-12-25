# Day 043 · ROC-AUC, Precision-Recall Curves, Thresholds and Calibration — ROC and PR curves with AUC
# Run: python example_1.py

import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=4000, weights=[0.9, 0.1], n_informative=6, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
for m in [LogisticRegression(max_iter=1000), RandomForestClassifier(random_state=0)]:
    m.fit(X_tr, y_tr); s = m.predict_proba(X_te)[:, 1]
    print(f"{type(m).__name__:<24} ROC-AUC={roc_auc_score(y_te, s):.3f}  AP={average_precision_score(y_te, s):.3f}")
    RocCurveDisplay.from_predictions(y_te, s, name=type(m).__name__, ax=a1)
    PrecisionRecallDisplay.from_predictions(y_te, s, name=type(m).__name__, ax=a2)
a1.plot([0, 1], [0, 1], "k--"); a2.axhline(y_te.mean(), ls="--", c="k", label="baseline")
fig.tight_layout(); plt.show()
