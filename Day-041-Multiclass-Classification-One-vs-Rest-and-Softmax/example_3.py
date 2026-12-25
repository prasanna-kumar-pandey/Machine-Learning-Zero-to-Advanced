# Day 041 · Multiclass Classification: One-vs-Rest and Softmax — Multi-label classification
# Run: python example_3.py

import numpy as np
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import hamming_loss

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 6))
action = (X[:, 0] + X[:, 1] > 0).astype(int)
comedy = (X[:, 2] - X[:, 3] > 0.5).astype(int)
romance = (X[:, 4] > 0.8).astype(int)
Y = np.column_stack([action, comedy, romance])           # a movie can have several genres
model = MultiOutputClassifier(LogisticRegression()).fit(X[:400], Y[:400])
pred = model.predict(X[400:])
print("example predictions [action, comedy, romance]:\n", pred[:5])
print("exact-match accuracy:", (pred == Y[400:]).all(axis=1).mean(), "| hamming loss:", round(hamming_loss(Y[400:], pred), 3))
