# Day 067 · t-SNE, UMAP and Manifold Learning — Isomap unrolls a Swiss roll
# Run: python example_2.py

import numpy as np
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, LocallyLinearEmbedding
from scipy.stats import spearmanr

X, t = make_swiss_roll(n_samples=1500, noise=0.05, random_state=0)       # t = the position along the roll
for name, model in [("PCA", PCA(2)), ("Isomap", Isomap(n_neighbors=12, n_components=2)),
                    ("LLE", LocallyLinearEmbedding(n_neighbors=12, n_components=2, random_state=0))]:
    Z = model.fit_transform(X)
    rho = max(abs(spearmanr(Z[:, 0], t)[0]), abs(spearmanr(Z[:, 1], t)[0]))
    print(f"{name:<7} how well it recovers the roll's position (|Spearman|) = {rho:.3f}")
