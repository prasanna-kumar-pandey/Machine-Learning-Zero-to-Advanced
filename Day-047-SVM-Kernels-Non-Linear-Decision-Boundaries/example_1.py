# Day 047 · SVM Kernels: Non-Linear Decision Boundaries — The kernel trick made visible
# Run: python example_1.py

import numpy as np
from sklearn.datasets import make_circles
from sklearn.svm import SVC

X, y = make_circles(n_samples=400, factor=0.4, noise=0.08, random_state=0)
print("linear SVM on circles:", SVC(kernel="linear").fit(X, y).score(X, y))
Z = np.column_stack([X, (X ** 2).sum(1)])          # add a 3rd feature: r² = x² + y²
print("linear SVM after adding r²:", SVC(kernel="linear").fit(Z, y).score(Z, y), "-> separable in 3D!")
print("RBF kernel (does that implicitly):", SVC(kernel="rbf").fit(X, y).score(X, y))
