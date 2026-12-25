# Day 078 · Machine Learning on Images: Pixels and Features — Data augmentation makes a model robust to shifts
# Run: python example_3.py

import numpy as np
from scipy.ndimage import shift, rotate
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

images, y = load_digits().images, load_digits().target
X_tr, X_te, y_tr, y_te = train_test_split(images, y, random_state=0)
rng = np.random.default_rng(0)
X_te_shifted = np.array([shift(im, (rng.integers(-1, 2), rng.integers(-1, 2)), mode="constant") for im in X_te])
aug = [X_tr] + [np.array([shift(im, (dy, dx), mode="constant") for im in X_tr]) for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]]
aug.append(np.array([rotate(im, 10, reshape=False) for im in X_tr]))
X_aug, y_aug = np.concatenate(aug), np.tile(y_tr, len(aug))
flat = lambda a: a.reshape(len(a), -1)
for name, (Xt, yt) in {"original train": (X_tr, y_tr), "augmented train (6x)": (X_aug, y_aug)}.items():
    knn = KNeighborsClassifier(3).fit(flat(Xt), yt)
    print(f"{name:<21} accuracy on clean test={knn.score(flat(X_te), y_te):.3f} | on shifted test={knn.score(flat(X_te_shifted), y_te):.3f}")
