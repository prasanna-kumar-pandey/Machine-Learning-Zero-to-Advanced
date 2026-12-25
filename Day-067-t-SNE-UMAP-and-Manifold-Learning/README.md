# Day 067 · t-SNE, UMAP and Manifold Learning

_Unsupervised Learning_

## Non-linear dimensionality reduction for visualisation
PCA is linear. Real data often lies on a curved **manifold** (a Swiss roll, handwritten digits).

| Method | Idea | Notes |
|--------|------|-------|
| **t-SNE** | keeps **local neighbourhoods**: similar points stay close | beautiful 2D plots; slow; **the distances between clusters and the cluster sizes mean nothing**; `perplexity` ≈ 5–50 |
| **UMAP** | builds a graph of the data, then lays it out | faster than t-SNE, keeps more global structure, can transform new data (`pip install umap-learn`) |
| Isomap | keeps geodesic distances | unrolls Swiss-roll shapes |
| LLE | locally linear embedding | |
| MDS | keeps pairwise distances | |

## ⚠️ Cautions
- Use these for **visualisation and exploration**, not as features for a model (t-SNE can't transform new points).
- Run several perplexities or seeds. Patterns that appear in only one run may not be real.

## Examples

### Example 1: t-SNE vs PCA on digits  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Isomap unrolls a Swiss roll  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Plotting embeddings (and UMAP if installed)  ([`example_3.py`](example_3.py))

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE

X, y = load_digits(return_X_y=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, perp in zip(axes, [5, 50]):
    Z = TSNE(2, perplexity=perp, init="pca", random_state=0).fit_transform(X)
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=5); ax.set_title(f"t-SNE perplexity={perp}")
fig.colorbar(sc, ax=axes, ticks=range(10))
try:
    import umap
    Zu = umap.UMAP(random_state=0).fit_transform(X)
    print("UMAP embedding shape:", Zu.shape)
except ImportError:
    print("pip install umap-learn  -> to try UMAP")
print("Different perplexities give different pictures: always try a few.")
plt.show()
```

## Practice

1. Run t-SNE with 3 different random seeds and compare the pictures.
2. Visualise the breast cancer dataset with t-SNE, coloured by diagnosis.
3. Explain why the size of a cluster in a t-SNE plot isn't meaningful.

---

[⬅ Day 066](../Day-066-Principal-Component-Analysis-PCA/README.md) · [🏠 Home](../README.md) · [Day 068 ➡](../Day-068-Other-Dimensionality-Reduction-LDA-Truncated-SVD-NMF-and-Kernel-PCA/README.md)
