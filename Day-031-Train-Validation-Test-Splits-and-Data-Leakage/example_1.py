# Day 031 · Train/Validation/Test Splits and Data Leakage — Stratified train/val/test split
# Run: python example_1.py

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=0)
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
for name, part in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(f"{name:<5} n={len(part):<4} positive rate={part.mean():.3f}")
_, _, _, y_bad = train_test_split(X, y, test_size=0.05, random_state=3)
print("without stratify, a small test set can get a skewed class ratio:", y_bad.mean().round(3))
