# Day 039 · The Bias-Variance Trade-off and Learning Curves — A validation curve to find the sweet spot
# Run: python example_3.py

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import validation_curve
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
depths = [1, 2, 3, 4, 6, 8, 12, 20]
tr, va = validation_curve(DecisionTreeClassifier(random_state=0), X, y, param_name="max_depth", param_range=depths, cv=5)
for d, t, v in zip(depths, tr.mean(1), va.mean(1)):
    print(f"max_depth={d:<3} train={t:.3f} val={v:.3f} {'█' * int((v - 0.85) * 200)}")
print("best depth:", depths[int(np.argmax(va.mean(1)))])
