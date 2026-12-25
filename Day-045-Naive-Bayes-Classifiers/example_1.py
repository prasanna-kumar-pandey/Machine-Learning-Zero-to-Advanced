# Day 045 · Naive Bayes Classifiers — Gaussian Naive Bayes from scratch
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

class GaussianNBScratch:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.mu = np.array([X[y == c].mean(0) for c in self.classes])
        self.var = np.array([X[y == c].var(0) + 1e-9 for c in self.classes])
        self.logprior = np.log(np.array([(y == c).mean() for c in self.classes]))
        return self
    def predict(self, X):
        ll = -0.5 * (np.log(2 * np.pi * self.var)[None] + (X[:, None, :] - self.mu[None]) ** 2 / self.var[None]).sum(-1)
        return self.classes[np.argmax(ll + self.logprior, axis=1)]

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
print("scratch accuracy:", (GaussianNBScratch().fit(X_tr, y_tr).predict(X_te) == y_te).mean().round(3))
print("sklearn accuracy:", round(GaussianNB().fit(X_tr, y_tr).score(X_te, y_te), 3))
