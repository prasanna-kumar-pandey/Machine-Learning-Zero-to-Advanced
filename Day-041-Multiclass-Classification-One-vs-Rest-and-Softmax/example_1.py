# Day 041 · Multiclass Classification: One-vs-Rest and Softmax — Softmax regression from scratch on iris
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=1)
sc = StandardScaler().fit(X_tr); X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
K = 3
Y = np.eye(K)[y_tr]                            # one-hot labels
W, b = np.zeros((X.shape[1], K)), np.zeros(K)
for epoch in range(1000):
    P = softmax(X_tr @ W + b)
    W -= 0.1 * X_tr.T @ (P - Y) / len(Y); b -= 0.1 * (P - Y).mean(axis=0)
    if epoch % 250 == 0:
        print(f"epoch {epoch}: cross-entropy = {-np.mean(np.log(P[np.arange(len(y_tr)), y_tr])):.4f}")
pred = softmax(X_te @ W + b).argmax(axis=1)
print("test accuracy:", (pred == y_te).mean().round(3))
print("probabilities for the first test flower:", softmax(X_te[:1] @ W + b).round(3))
