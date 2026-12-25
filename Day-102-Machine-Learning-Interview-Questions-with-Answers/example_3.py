# Day 102 · Machine Learning Interview Questions (with Answers) — Proving key answers: leakage, scaling and the curse of dimensionality
# Run: python example_3.py

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
Xn, yn = rng.normal(size=(80, 3000)), rng.integers(0, 2, 80)
leak = cross_val_score(LogisticRegression(), SelectKBest(f_classif, k=10).fit_transform(Xn, yn), yn, cv=5).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=10), LogisticRegression()), Xn, yn, cv=5).mean()
print(f"Q8 leakage on pure noise: leaky CV={leak:.2f} vs honest CV={honest:.2f} (the truth is 0.5)")
Xw, yw = load_wine(return_X_y=True)
print(f"Q45 KNN on wine: unscaled={cross_val_score(KNeighborsClassifier(), Xw, yw, cv=5).mean():.3f} vs scaled={cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier()), Xw, yw, cv=5).mean():.3f}")
for d in [2, 50, 1000]:
    P = rng.random((300, d)); dist = np.linalg.norm(P[1:] - P[0], axis=1)
    print(f"Q9 d={d:<5} nearest/farthest distance ratio = {dist.min() / dist.max():.2f}")
