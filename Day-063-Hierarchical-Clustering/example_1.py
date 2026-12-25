# Day 063 · Hierarchical Clustering — Dendrogram with scipy
# Run: python example_1.py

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
