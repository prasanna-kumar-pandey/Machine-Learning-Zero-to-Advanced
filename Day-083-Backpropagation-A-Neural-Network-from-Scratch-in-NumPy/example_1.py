# Day 083 · Backpropagation: A Neural Network from Scratch in NumPy — A 2-layer MLP class from scratch
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

class MLPScratch:
    def __init__(self, n_in, n_hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)); self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)); self.b2 = np.zeros(n_out)
    def forward(self, X):
        self.X = X; self.Z1 = X @ self.W1 + self.b1; self.A1 = np.maximum(0, self.Z1)
        Z2 = self.A1 @ self.W2 + self.b2
        E = np.exp(Z2 - Z2.max(1, keepdims=True)); self.P = E / E.sum(1, keepdims=True)
        return self.P
    def backward(self, Y, lr):
        n = len(Y)
        dZ2 = (self.P - Y) / n
        dW2, db2 = self.A1.T @ dZ2, dZ2.sum(0)
        dZ1 = (dZ2 @ self.W2.T) * (self.Z1 > 0)
        dW1, db1 = self.X.T @ dZ1, dZ1.sum(0)
        for p, g in [(self.W1, dW1), (self.b1, db1), (self.W2, dW2), (self.b2, db2)]:
            p -= lr * g

X, y = load_digits(return_X_y=True); X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
Y_tr = np.eye(10)[y_tr]
net = MLPScratch(64, 64, 10)
rng = np.random.default_rng(0)
for epoch in range(1, 41):
    for idx in np.array_split(rng.permutation(len(X_tr)), len(X_tr) // 32):     # mini-batches of 32
        net.forward(X_tr[idx]); net.backward(Y_tr[idx], lr=0.1)
    if epoch % 10 == 0:
        loss = -np.mean(np.log(net.forward(X_tr)[np.arange(len(y_tr)), y_tr] + 1e-12))
        acc = (net.forward(X_te).argmax(1) == y_te).mean()
        print(f"epoch {epoch}: train loss={loss:.4f}  test accuracy={acc:.4f}")
