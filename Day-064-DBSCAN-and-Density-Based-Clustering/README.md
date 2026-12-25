# Day 064 · DBSCAN and Density-Based Clustering

_Unsupervised Learning_

## DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
- **eps**: the neighbourhood radius. **min_samples**: how many points make a dense region.
- **Core point**: has at least min_samples neighbours within eps.
- **Border point**: within eps of a core point, but not a core point itself.
- **Noise**: everything else. It gets the label **−1**, so outlier detection comes for free!

Clusters are chains of core points that can reach each other.

## Pros and cons
✅ Finds clusters of **any shape**, needs no k, and labels outliers.
❌ Struggles when clusters have **different densities**, and is sensitive to eps (scale the features first).

## Choosing eps: the k-distance plot
Sort each point's distance to its k-th nearest neighbour (k = min_samples) and look for the "knee" in the curve.

## Variants
**HDBSCAN** (in sklearn ≥ 1.3) handles varying densities and needs no eps. **OPTICS** orders the points by reachability.

## Examples

### Example 1: DBSCAN on moons with noise  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

X, y = make_moons(n_samples=500, noise=0.07, random_state=0)
X = np.vstack([X, np.random.default_rng(0).uniform(-1.5, 2.5, (20, 2))])     # add 20 noise points
y = np.concatenate([y, -np.ones(20, int)])
db = DBSCAN(eps=0.2, min_samples=5).fit(X)
labels = db.labels_
print("clusters found:", len(set(labels)) - (-1 in labels), "| noise points:", (labels == -1).sum())
print("ARI on the real points: DBSCAN =", round(adjusted_rand_score(y[:500], labels[:500]), 3),
      "| KMeans =", round(adjusted_rand_score(y[:500], KMeans(2, n_init=10, random_state=0).fit_predict(X)[:500]), 3))
```

### Example 2: Choosing eps with a k-distance curve  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs
from sklearn.neighbors import NearestNeighbors

X, _ = make_blobs(n_samples=600, centers=4, cluster_std=0.6, random_state=2)
k = 5
d, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
kd = np.sort(d[:, -1])
knee = kd[np.argmax(np.diff(kd, 2)) + 1]
print("k-distance percentiles:", np.percentile(kd, [50, 90, 95, 99]).round(3), "| knee ≈", round(knee, 3))
for eps in [0.2, 0.4, round(knee, 2), 1.5]:
    lab = DBSCAN(eps=eps, min_samples=k).fit_predict(X)
    print(f"eps={eps:<5} clusters={len(set(lab)) - (-1 in lab):<3} noise={(lab == -1).sum()}")
```

### Example 3: HDBSCAN copes with different densities  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score

rng = np.random.default_rng(0)
dense = rng.normal([0, 0], 0.2, (300, 2))
sparse = rng.normal([4, 4], 1.0, (300, 2))
X = np.vstack([dense, sparse]); y = np.repeat([0, 1], 300)
for eps in [0.15, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=10).fit_predict(X)
    print(f"DBSCAN eps={eps:<5} clusters={len(set(lab)) - (-1 in lab)} noise={(lab == -1).sum():<4} ARI={adjusted_rand_score(y, lab):.3f}")
lab = HDBSCAN(min_cluster_size=20).fit_predict(X)
print(f"HDBSCAN           clusters={len(set(lab)) - (-1 in lab)} noise={(lab == -1).sum():<4} ARI={adjusted_rand_score(y, lab):.3f}")
```

## Practice

1. Use DBSCAN to find GPS "hotspots" in latitude/longitude data (use the haversine metric).
2. Plot the k-distance curve and mark the knee you choose.
3. Compare DBSCAN, HDBSCAN and OPTICS on the same data.

---

[⬅ Day 063](../Day-063-Hierarchical-Clustering/README.md) · [🏠 Home](../README.md) · [Day 065 ➡](../Day-065-Gaussian-Mixture-Models-and-the-EM-Algorithm/README.md)
