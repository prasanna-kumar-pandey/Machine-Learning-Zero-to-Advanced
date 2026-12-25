# Day 080 · Online and Incremental Learning — Out-of-core training with partial_fit
# Run: python example_1.py

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=100_000, n_features=20, n_informative=8, random_state=0)
X_test, y_test = X[-10_000:], y[-10_000:]
clf, scaler = SGDClassifier(loss="log_loss", random_state=0), StandardScaler()
for i, start in enumerate(range(0, 90_000, 10_000)):         # pretend each chunk was read from disk
    Xc, yc = X[start:start + 10_000], y[start:start + 10_000]
    scaler.partial_fit(Xc)
    clf.partial_fit(scaler.transform(Xc), yc, classes=[0, 1])
    if i % 2 == 0:
        print(f"after chunk {i + 1}: test accuracy = {clf.score(scaler.transform(X_test), y_test):.4f}")
