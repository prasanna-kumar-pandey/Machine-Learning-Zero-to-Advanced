# Day 067 · t-SNE, UMAP and Manifold Learning — t-SNE vs PCA on digits
# Run: python example_1.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

X, y = load_digits(return_X_y=True)
emb = {"PCA 2D": PCA(2).fit_transform(X),
       "t-SNE 2D": TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)}
for name, Z in emb.items():
    acc = cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()
    print(f"{name:<9} how well the classes separate (KNN accuracy in 2D) = {acc:.3f}")
print("t-SNE keeps neighbourhoods, so the digits form clean islands in 2D")
