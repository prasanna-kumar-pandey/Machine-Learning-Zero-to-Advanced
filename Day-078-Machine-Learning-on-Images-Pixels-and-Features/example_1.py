# Day 078 · Machine Learning on Images: Pixels and Features — Digits: raw pixels with classic ML
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

digits = load_digits()
print("image shape:", digits.images[0].shape, "| flattened:", digits.data[0].shape, "| pixel range:", digits.data.min(), "-", digits.data.max())
X_tr, X_te, y_tr, y_te = train_test_split(digits.data / 16.0, digits.target, random_state=0)
clf = SVC(gamma=0.05, C=10).fit(X_tr, y_tr)
print("SVM on raw pixels accuracy:", round(clf.score(X_te, y_te), 4))
wrong = np.flatnonzero(clf.predict(X_te) != y_te)
print("misclassified examples (true -> predicted):", [(int(y_te[i]), int(clf.predict(X_te[i:i + 1])[0])) for i in wrong[:6]])
