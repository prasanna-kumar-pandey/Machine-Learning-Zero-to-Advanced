# Day 043 · ROC-AUC, Precision-Recall Curves, Thresholds and Calibration — Calibration curves and fixing calibration
# Run: python example_3.py

import numpy as np
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC

X, y = make_classification(n_samples=10000, n_informative=4, n_redundant=6, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
for name, m in [("GaussianNB (overconfident)", GaussianNB()), ("NB + isotonic", CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=3)),
                ("LinearSVC + sigmoid", CalibratedClassifierCV(LinearSVC(), cv=3))]:
    p = m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_te, p, n_bins=5)
    print(f"{name:<27} Brier={brier_score_loss(y_te, p):.4f}  predicted={mean_pred.round(2)}  actual={frac_pos.round(2)}")
