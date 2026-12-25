# Day 062 · K-Means Clustering

_Unsupervised Learning_

## The algorithm (Lloyd's)
1. Choose **k** and initialise k centroids (k-means++ spreads them out).
2. **Assign** each point to its nearest centroid.
3. **Update** each centroid to the mean of its points.
4. Repeat until the assignments stop changing.

It minimises the **inertia** (the within-cluster sum of squares).

## Choosing k
- **Elbow method**: plot inertia against k and look for the bend.
- **Silhouette score**: −1 to 1, higher is better. It compares cohesion with separation.
- Davies-Bouldin (lower is better) and Calinski-Harabasz (higher is better).
- Domain knowledge (for example, "we want 4 customer segments").

## Assumptions and limits
- Clusters are **spherical**, similar in size and similar in density.
- Sensitive to **scale** (standardise first!), to outliers, and to the initialisation (use `n_init`).
- It fails on moons, rings and elongated clusters (use DBSCAN or GMM instead).
- `MiniBatchKMeans` handles very large datasets.

## Examples

### Example 1: K-Means from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import make_blobs

def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for it in range(iters):
        labels = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)    # assign step
        newC = np.array([X[labels == j].mean(0) if (labels == j).any() else C[j] for j in range(k)])   # update step
        if np.allclose(newC, C):
            break
        C = newC
    inertia = ((X - C[labels]) ** 2).sum()
    return labels, C, inertia, it + 1

X, y_true = make_blobs(n_samples=600, centers=4, cluster_std=0.9, random_state=3)
labels, C, inertia, iters = kmeans(X, 4)
print(f"converged in {iters} iterations, inertia = {inertia:.1f}")
print("cluster sizes:", np.bincount(labels), "| centroids:\n", C.round(2))
```

### Example 2: Elbow method and silhouette score  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score, davies_bouldin_score

X, _ = make_blobs(n_samples=800, centers=5, cluster_std=1.0, random_state=7)
print(f"{'k':>2} {'inertia':>9} {'silhouette':>10} {'davies-bouldin':>14}")
sil = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    sil[k] = silhouette_score(X, km.labels_)
    print(f"{k:>2} {km.inertia_:>9.0f} {sil[k]:>10.3f} {davies_bouldin_score(X, km.labels_):>14.3f}")
print(f"The silhouette peaks at k={max(sil, key=sil.get)} (the data was generated with 5 clusters).")
```

### Example 3: Where K-Means fails, and image colour quantisation  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_moons, load_sample_image
from sklearn.metrics import adjusted_rand_score

X, y = make_moons(n_samples=500, noise=0.05, random_state=0)
km = KMeans(2, n_init=10, random_state=0).fit(X)
print("K-Means on moons, agreement with the true shapes (ARI):", round(adjusted_rand_score(y, km.labels_), 3), "-> poor, the clusters aren't spherical")
img = load_sample_image("china.jpg")[::4, ::4] / 255.0
pixels = img.reshape(-1, 3)
for k in [2, 8, 32]:
    km = KMeans(k, n_init=3, random_state=0).fit(pixels[::10])
    compressed = km.cluster_centers_[km.predict(pixels)]
    err = np.sqrt(((compressed - pixels) ** 2).mean())
    print(f"{k:>2} colours: RMSE {err:.4f}, storage per pixel {np.log2(k):.0f} bits instead of 24")
```

## Practice

1. Add k-means++ initialisation to the from-scratch version.
2. Cluster the wine dataset with and without scaling. What changes?
3. Use MiniBatchKMeans on 1 million points and time it.

---

[⬅ Day 061](../Day-061-Model-Interpretability-and-Explainable-AI/README.md) · [🏠 Home](../README.md) · [Day 063 ➡](../Day-063-Hierarchical-Clustering/README.md)
