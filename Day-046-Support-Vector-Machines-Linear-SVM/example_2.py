# Day 046 · Support Vector Machines (Linear SVM) — Support vectors and the effect of C
# Run: python example_2.py

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.svm import SVC

X, y = make_blobs(n_samples=200, centers=2, cluster_std=2.2, random_state=0)
for C in [0.01, 0.1, 1, 100]:
    m = SVC(kernel="linear", C=C).fit(X, y)
    print(f"C={C:<6} support vectors={m.n_support_.sum():<4} margin={2 / np.linalg.norm(m.coef_):.3f} train acc={m.score(X, y):.3f}")
