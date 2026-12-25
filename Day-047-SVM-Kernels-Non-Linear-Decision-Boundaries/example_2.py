# Day 047 · SVM Kernels: Non-Linear Decision Boundaries — The effect of gamma and C on the decision boundary
# Run: python example_2.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_moons(n_samples=300, noise=0.25, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 200), np.linspace(-1, 1.5, 200))
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (g, C) in zip(axes, [(0.1, 1), (1, 1), (50, 100)]):
    m = SVC(gamma=g, C=C).fit(X_tr, y_tr)
    ax.contourf(xx, yy, m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape), alpha=0.3, cmap="coolwarm")
    ax.scatter(X_tr[:, 0], X_tr[:, 1], c=y_tr, cmap="coolwarm", s=12)
    ax.set_title(f"γ={g}, C={C}: train {m.score(X_tr, y_tr):.2f} / test {m.score(X_te, y_te):.2f}")
    print(f"gamma={g:<4} C={C:<4} train={m.score(X_tr, y_tr):.3f} test={m.score(X_te, y_te):.3f} SVs={m.n_support_.sum()}")
fig.tight_layout(); plt.show()
