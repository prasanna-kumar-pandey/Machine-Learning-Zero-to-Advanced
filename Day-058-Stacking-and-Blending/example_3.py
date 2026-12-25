# Day 058 · Stacking and Blending — Blending with a holdout set
# Run: python example_3.py

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=6000, n_features=25, n_informative=10, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
X_fit, X_hold, y_fit, y_hold = train_test_split(X_tr, y_tr, test_size=0.3, random_state=0)
bases = [RandomForestClassifier(n_estimators=200, random_state=0), ExtraTreesClassifier(n_estimators=200, random_state=0),
         LogisticRegression(max_iter=1000)]
hold = np.column_stack([b.fit(X_fit, y_fit).predict_proba(X_hold)[:, 1] for b in bases])
test = np.column_stack([b.predict_proba(X_te)[:, 1] for b in bases])
blender = LogisticRegression().fit(hold, y_hold)
for name, col in zip(["RF", "ET", "LR"], test.T):
    print(f"{name}: AUC {roc_auc_score(y_te, col):.4f}")
print(f"Blend: AUC {roc_auc_score(y_te, blender.predict_proba(test)[:, 1]):.4f}  | simple average: {roc_auc_score(y_te, test.mean(1)):.4f}")
