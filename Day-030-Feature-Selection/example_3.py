# Day 030 · Feature Selection — Embedded selection and the leakage trap
# Run: python example_3.py

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))            # pure noise features
y = rng.integers(0, 2, 100)                 # random labels: the true accuracy is 50%
leaky = SelectKBest(f_classif, k=20).fit(X, y).transform(X)        # WRONG: selected using every row
print("selection BEFORE CV (leakage): accuracy =", cross_val_score(LogisticRegression(), leaky, y, cv=5).mean().round(3))
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
print("selection INSIDE the pipeline (honest): accuracy =", cross_val_score(pipe, X, y, cv=5).mean().round(3))
l1 = SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.1))
from sklearn.datasets import load_breast_cancer
Xb, yb = load_breast_cancer(return_X_y=True)
from sklearn.preprocessing import StandardScaler
print("L1 kept", l1.fit(StandardScaler().fit_transform(Xb), yb).get_support().sum(), "of 30 breast cancer features")
