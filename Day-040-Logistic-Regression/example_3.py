# Day 040 · Logistic Regression — Decision boundary and the effect of C
# Run: python example_3.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=300, n_features=2, n_redundant=0, n_informative=2, class_sep=1.0, random_state=4)
xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200), np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200))
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, C in zip(axes, [0.001, 0.1, 100]):
    m = LogisticRegression(C=C).fit(X, y)
    probs = m.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, probs, levels=20, cmap="RdBu", alpha=0.6); ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="k", s=15)
    ax.set_title(f"C={C}  |w|={np.linalg.norm(m.coef_):.2f}  acc={m.score(X, y):.2f}")
fig.tight_layout(); print("A smaller C gives smaller weights and softer probabilities"); plt.show()
