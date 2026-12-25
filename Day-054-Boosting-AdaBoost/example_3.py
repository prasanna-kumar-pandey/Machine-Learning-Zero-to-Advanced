# Day 054 · Boosting: AdaBoost — AdaBoost is sensitive to label noise
# Run: python example_3.py

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=3000, n_informative=6, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
rng = np.random.default_rng(0)
for noise in [0.0, 0.1, 0.25]:
    y_noisy = y_tr.copy(); flip = rng.random(len(y_tr)) < noise; y_noisy[flip] = 1 - y_noisy[flip]
    ada = AdaBoostClassifier(n_estimators=300, random_state=0).fit(X_tr, y_noisy).score(X_te, y_te)
    rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(X_tr, y_noisy).score(X_te, y_te)
    print(f"label noise {noise:.0%}: AdaBoost={ada:.3f}  RandomForest={rf:.3f}")
