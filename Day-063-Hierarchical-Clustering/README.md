# Day 063 · Hierarchical Clustering

_Unsupervised Learning_

## Agglomerative (bottom-up)
Start with every point as its own cluster, then repeatedly **merge the two closest clusters** until only one is left. The result is a **dendrogram** (a tree of merges). Cut it at any height to get k clusters.

## Linkage: how to measure the distance between two clusters
| Linkage | Distance used | Behaviour |
|---------|---------------|-----------|
| **Ward** | the increase in variance | compact, similar-sized clusters (the default) |
| Complete | the farthest pair of points | compact clusters, sensitive to outliers |
| Average | the average over all pairs | a balance |
| Single | the closest pair of points | can follow chains and odd shapes ("chaining") |

## Pros and cons
✅ No need to choose k in advance, a dendrogram you can interpret, any distance metric.
❌ O(n²) memory, O(n³) time, so it's slow beyond about 10k points. Merges can't be undone.

Divisive (top-down) clustering is the reverse: start with one cluster and split it.

## Examples

### Example 1: Dendrogram with scipy  ([`example_1.py`](example_1.py))

```python
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

rng = np.random.default_rng(0)
cities = ["Delhi", "Gurgaon", "Noida", "Mumbai", "Pune", "Thane", "Chennai", "Bengaluru", "Kurukshetra"]
coords = np.array([[28.6, 77.2], [28.5, 77.0], [28.5, 77.4], [19.1, 72.9], [18.5, 73.9], [19.2, 73.0], [13.1, 80.3], [12.97, 77.6], [29.97, 76.9]])
Z = linkage(coords, method="ward")
print("clusters at k=3:", dict(zip(cities, fcluster(Z, 3, criterion="maxclust").tolist())))
dendrogram(Z, labels=cities, leaf_rotation=45)
plt.title("Cities grouped by location (Ward linkage)"); plt.ylabel("merge distance"); plt.tight_layout(); plt.show()
```

### Example 2: Comparing linkage methods  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_moons, make_blobs
from sklearn.metrics import adjusted_rand_score

Xm, ym = make_moons(400, noise=0.05, random_state=0)
Xb, yb = make_blobs(400, centers=3, cluster_std=[1.0, 2.5, 0.5], random_state=1)
for link in ["ward", "complete", "average", "single"]:
    am = adjusted_rand_score(ym, AgglomerativeClustering(2, linkage=link).fit_predict(Xm))
    ab = adjusted_rand_score(yb, AgglomerativeClustering(3, linkage=link).fit_predict(Xb))
    print(f"{link:<9} moons ARI={am:.3f}   blobs ARI={ab:.3f}")
print("single linkage follows the moon shapes; ward is best on blobs")
```

### Example 3: Clustering with a distance threshold instead of k  ([`example_3.py`](example_3.py))

```python
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import numpy as np

X = StandardScaler().fit_transform(load_iris().data)
for thr in [20, 10, 5, 3]:
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, linkage="ward").fit(X)
    print(f"distance threshold {thr:>2} -> {model.n_clusters_} clusters, sizes {np.bincount(model.labels_)}")
```

## Practice

1. Cluster customers hierarchically and cut the dendrogram at 4 clusters.
2. Use cosine distance with average linkage on text vectors.
3. Find the natural k by locating the largest gap in the dendrogram's merge heights.

---

[⬅ Day 062](../Day-062-K-Means-Clustering/README.md) · [🏠 Home](../README.md) · [Day 064 ➡](../Day-064-DBSCAN-and-Density-Based-Clustering/README.md)
