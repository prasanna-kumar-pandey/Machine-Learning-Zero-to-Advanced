# Day 054 · Boosting: AdaBoost — AdaBoost from scratch with stumps
# Run: python example_1.py

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=1500, n_features=10, n_informative=5, random_state=0)
y = np.where(y == 0, -1, 1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
w = np.full(len(y_tr), 1 / len(y_tr))
stumps, alphas = [], []
for t in range(1, 101):
    stump = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr, sample_weight=w)
    pred = stump.predict(X_tr)
    err = w[pred != y_tr].sum()
    alpha = 0.5 * np.log((1 - err) / (err + 1e-10))
    w *= np.exp(-alpha * y_tr * pred); w /= w.sum()            # mistakes get heavier
    stumps.append(stump); alphas.append(alpha)
    if t in (1, 5, 20, 100):
        F = sum(a * s.predict(X_te) for a, s in zip(alphas, stumps))
        print(f"{t:>3} stumps: test accuracy = {(np.sign(F) == y_te).mean():.3f}  (this stump's error {err:.3f}, say {alpha:.3f})")
