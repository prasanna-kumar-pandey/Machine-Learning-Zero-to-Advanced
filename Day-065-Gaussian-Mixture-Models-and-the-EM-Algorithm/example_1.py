# Day 065 · Gaussian Mixture Models and the EM Algorithm — GMM vs K-Means on elongated clusters
# Run: python example_1.py

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

rng = np.random.default_rng(0)
A = rng.multivariate_normal([0, 0], [[6, 5.5], [5.5, 6]], 300)
B = rng.multivariate_normal([4, -2], [[6, 5.5], [5.5, 6]], 300)
X = np.vstack([A, B]); y = np.repeat([0, 1], 300)
km = KMeans(2, n_init=10, random_state=0).fit_predict(X)
gmm = GaussianMixture(2, covariance_type="full", random_state=0).fit(X)
print("K-Means ARI:", round(adjusted_rand_score(y, km), 3))
print("GMM ARI    :", round(adjusted_rand_score(y, gmm.predict(X)), 3))
print("soft probabilities for 3 points:\n", gmm.predict_proba(X[[0, 150, 450]]).round(3))
