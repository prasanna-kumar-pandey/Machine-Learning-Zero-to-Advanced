# Day 047 · SVM Kernels: Non-Linear Decision Boundaries — Tuning an RBF SVM, and a kernel approximation for speed
# Run: python example_3.py

import time
from sklearn.datasets import load_digits
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
grid = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1]}, cv=5).fit(X, y)
print("best:", grid.best_params_, "accuracy:", round(grid.best_score_, 4))
t = time.perf_counter()
approx = make_pipeline(StandardScaler(), Nystroem(gamma=0.01, n_components=400, random_state=0), SGDClassifier(random_state=0))
print("Nystroem + linear:", cross_val_score(approx, X, y, cv=5).mean().round(4), f"({time.perf_counter() - t:.1f}s)")
