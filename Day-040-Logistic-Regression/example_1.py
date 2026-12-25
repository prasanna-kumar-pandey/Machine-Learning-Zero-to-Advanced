# Day 040 · Logistic Regression — Logistic regression from scratch
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class LogisticRegressionScratch:
    def __init__(self, lr=0.1, epochs=2000, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    def fit(self, X, y):
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        for _ in range(self.epochs):
            p = self.sigmoid(X @ self.w + self.b)
            self.w -= self.lr * (X.T @ (p - y) / len(y) + self.l2 * self.w)
            self.b -= self.lr * (p - y).mean()
        return self
    def predict_proba(self, X):
        return self.sigmoid(X @ self.w + self.b)
    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
sc = StandardScaler().fit(X_tr)
m = LogisticRegressionScratch().fit(sc.transform(X_tr), y_tr)
print("from-scratch test accuracy:", (m.predict(sc.transform(X_te)) == y_te).mean().round(4))
print("first 5 probabilities:", m.predict_proba(sc.transform(X_te[:5])).round(3), "true:", y_te[:5])
