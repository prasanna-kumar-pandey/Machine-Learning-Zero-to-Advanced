# Day 039 · The Bias-Variance Trade-off and Learning Curves — Learning curves
# Run: python example_2.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import learning_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
for name, model in [("GaussianNB (high bias)", GaussianNB()), ("SVC rbf", SVC(gamma=0.001))]:
    sizes, tr, va = learning_curve(model, X, y, cv=5, train_sizes=np.linspace(0.1, 1, 5))
    print(name)
    for s, t, v in zip(sizes, tr.mean(1), va.mean(1)):
        print(f"   n={s:<5} train={t:.3f}  validation={v:.3f}  gap={t - v:.3f}")
