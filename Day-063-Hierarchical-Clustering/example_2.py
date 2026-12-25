# Day 063 · Hierarchical Clustering — Comparing linkage methods
# Run: python example_2.py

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
