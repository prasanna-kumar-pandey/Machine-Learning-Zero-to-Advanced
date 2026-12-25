# Day 065 · Gaussian Mixture Models and the EM Algorithm

_Unsupervised Learning_

## Soft clustering
A GMM assumes the data comes from a **mixture of K Gaussians**, each with its own mean, covariance and weight. Every point gets a **probability** of belonging to each cluster (unlike K-Means' hard labels).

## The EM algorithm
- **E-step**: compute each point's responsibilities (the probability it belongs to each component).
- **M-step**: update the means, covariances and weights using those responsibilities.
- Repeat until the likelihood stops improving. (K-Means is a special case of EM with hard assignments.)

## Covariance types
`full` (any ellipse), `tied`, `diag`, `spherical`.

## Choosing K
**BIC / AIC**: lower is better. They penalise extra components.

## Uses
Soft clustering, **density estimation**, anomaly detection (low likelihood means unusual), generating new samples, and speaker identification.

## Examples

### Example 1: GMM vs K-Means on elongated clusters  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: EM from scratch in 1D  ([`example_2.py`](example_2.py))

```python
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(1)
x = np.concatenate([rng.normal(-2, 0.8, 400), rng.normal(3, 1.5, 600)])
mu, sigma, pi = np.array([-1.0, 1.0]), np.array([1.0, 1.0]), np.array([0.5, 0.5])
for it in range(50):
    resp = pi * norm.pdf(x[:, None], mu, sigma)                 # E-step
    ll = np.log(resp.sum(1)).sum()
    resp /= resp.sum(1, keepdims=True)
    Nk = resp.sum(0)                                            # M-step
    mu = (resp * x[:, None]).sum(0) / Nk
    sigma = np.sqrt((resp * (x[:, None] - mu) ** 2).sum(0) / Nk)
    pi = Nk / len(x)
    if it in (0, 5, 49):
        print(f"iteration {it:>2}: log-likelihood={ll:9.2f}  mu={mu.round(2)}  sigma={sigma.round(2)}  weights={pi.round(2)}")
print("the truth: mu=[-2, 3], sigma=[0.8, 1.5], weights=[0.4, 0.6]")
```

### Example 3: Choosing K with BIC, and density-based anomaly detection  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

X, _ = make_blobs(n_samples=900, centers=3, cluster_std=[0.5, 1.0, 1.5], random_state=4)
for k in range(1, 7):
    g = GaussianMixture(k, random_state=0).fit(X)
    print(f"K={k}: BIC={g.bic(X):8.1f}  AIC={g.aic(X):8.1f}")
best = GaussianMixture(3, random_state=0).fit(X)
scores = best.score_samples(X)                       # log-density of each point
threshold = np.percentile(scores, 1)
new_points = np.array([[0, 0], [20, 20]])
print("log-density of new points:", best.score_samples(new_points).round(1), "| anomaly threshold:", round(threshold, 1))
print("samples generated from the model:\n", best.sample(3)[0].round(2))
```

## Practice

1. Compare the 4 covariance types using BIC.
2. Build a 2D EM from scratch with full covariance matrices.
3. Use a GMM to model normal transformer temperature readings and flag unusual ones.

---

[⬅ Day 064](../Day-064-DBSCAN-and-Density-Based-Clustering/README.md) · [🏠 Home](../README.md) · [Day 066 ➡](../Day-066-Principal-Component-Analysis-PCA/README.md)
