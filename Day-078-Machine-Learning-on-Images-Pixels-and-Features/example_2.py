# Day 078 · Machine Learning on Images: Pixels and Features — Edges and HOG-style features from scratch
# Run: python example_2.py

import numpy as np
from scipy.ndimage import sobel
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

images, y = load_digits(return_X_y=False).images, load_digits().target

def hog_features(img, cells=2, bins=6):
    gx, gy = sobel(img, axis=1), sobel(img, axis=0)
    mag, ang = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    h, w = img.shape; ch, cw = h // cells, w // cells
    feats = []
    for i in range(cells):
        for j in range(cells):
            m = mag[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].ravel(); a = ang[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].ravel()
            hist, _ = np.histogram(a, bins=bins, range=(0, np.pi), weights=m)
            feats.extend(hist / (np.linalg.norm(hist) + 1e-6))
    return np.array(feats)

H = np.array([hog_features(im) for im in images])
print("HOG feature length:", H.shape[1], "(vs 64 raw pixels)")
print("logistic on raw pixels:", cross_val_score(LogisticRegression(max_iter=3000), images.reshape(len(images), -1), y, cv=5).mean().round(4))
print("logistic on HOG       :", cross_val_score(LogisticRegression(max_iter=3000), H, y, cv=5).mean().round(4))
print("logistic on both      :", cross_val_score(LogisticRegression(max_iter=3000), np.hstack([images.reshape(len(images), -1) / 16, H]), y, cv=5).mean().round(4))
