# Day 071 · Semi-Supervised and Self-Training — Label spreading with only 10 labels
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
rng = np.random.default_rng(0)
labelled = np.concatenate([rng.choice(np.flatnonzero(y == c), 1, replace=False) for c in range(10)])   # 1 per digit
y_partial = np.full_like(y, -1); y_partial[labelled] = y[labelled]
sup = SVC(gamma=0.001).fit(X[labelled], y[labelled])
print("supervised on 10 labels only:", round(sup.score(X, y), 3))
ls = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2).fit(X, y_partial)
print("label spreading (10 labels + 1787 unlabelled):", round((ls.transduction_ == y).mean(), 3))
