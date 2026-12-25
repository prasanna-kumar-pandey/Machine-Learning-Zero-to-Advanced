# Day 062 · K-Means Clustering — Where K-Means fails, and image colour quantisation
# Run: python example_3.py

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
