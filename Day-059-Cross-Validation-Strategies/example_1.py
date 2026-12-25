# Day 059 · Cross-Validation Strategies — Comparing CV strategies
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (KFold, StratifiedKFold, RepeatedStratifiedKFold, ShuffleSplit, LeaveOneOut, cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
for name, cv in [("KFold(5)", KFold(5, shuffle=True, random_state=0)), ("StratifiedKFold(10)", StratifiedKFold(10, shuffle=True, random_state=0)),
                 ("Repeated 5x3", RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)), ("ShuffleSplit", ShuffleSplit(10, test_size=0.2, random_state=0))]:
    s = cross_val_score(model, X, y, cv=cv)
    print(f"{name:<20} {s.mean():.4f} ± {s.std():.4f}  ({len(s)} fits)")
loo = cross_val_score(model, X[:150], y[:150], cv=LeaveOneOut())
print(f"LeaveOneOut (first 150 rows): {loo.mean():.4f} with {len(loo)} fits")
