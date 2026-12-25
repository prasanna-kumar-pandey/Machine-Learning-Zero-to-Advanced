# Day 052 · Bagging and Random Forest — The number of trees and the OOB score
# Run: python example_3.py

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier

X, y = load_wine(return_X_y=True)
for n in [5, 20, 50, 200, 500]:
    rf = RandomForestClassifier(n_estimators=n, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
    print(f"trees={n:<4} OOB accuracy={rf.oob_score_:.4f}")
for mf in [1, "sqrt", 0.5, None]:
    rf = RandomForestClassifier(n_estimators=300, max_features=mf, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
    print(f"max_features={str(mf):<5} OOB={rf.oob_score_:.4f}")
