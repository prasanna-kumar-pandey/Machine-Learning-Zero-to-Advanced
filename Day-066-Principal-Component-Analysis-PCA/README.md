# Day 066 · Principal Component Analysis (PCA)

_Unsupervised Learning_

## The goal
Reduce the number of features while **keeping as much variance (information) as possible**.

## How it works
1. **Centre** the data (and standardise it if the features are in different units).
2. Compute the **covariance matrix**, or use the SVD of X directly.
3. The **eigenvectors** are the principal components: new orthogonal axes ordered by variance.
4. The **eigenvalues** give the variance along each one, which is the **explained variance ratio**.
5. **Project** the data onto the top k components.

## Uses
- **Visualisation** (down to 2D or 3D).
- **Speeding up** models, and fighting the curse of dimensionality.
- Noise reduction, compression.
- Removing multicollinearity (the components are uncorrelated).

## Choosing k
Keep enough components to explain 90–99% of the variance (`PCA(n_components=0.95)`), or look for the elbow in the scree plot.

⚠️ PCA is **linear** and **unsupervised**: it ignores the labels, so the directions with the most variance aren't always the most useful for prediction. The components are also hard to interpret.

## Examples

### Example 1: PCA from scratch vs sklearn  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X = StandardScaler().fit_transform(load_iris().data)
C = np.cov(X, rowvar=False)
vals, vecs = np.linalg.eigh(C)
order = np.argsort(vals)[::-1]; vals, vecs = vals[order], vecs[:, order]
Z_scratch = X @ vecs[:, :2]
print("explained variance ratio (scratch):", (vals / vals.sum()).round(4))
pca = PCA(n_components=2).fit(X)
print("explained variance ratio (sklearn):", pca.explained_variance_ratio_.round(4))
print("same projection (up to sign):", np.allclose(np.abs(Z_scratch), np.abs(pca.transform(X))))
print("PC1 loadings (how much each feature contributes):", dict(zip(load_iris().feature_names, pca.components_[0].round(3).tolist())))
```

### Example 2: How many components? Cumulative variance on digits  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
for target in [0.5, 0.8, 0.9, 0.95, 0.99]:
    print(f"{target:.0%} of the variance needs {np.searchsorted(cum, target) + 1} of the 64 components")
for k in [5, 10, 20, 40, 64]:
    acc = cross_val_score(make_pipeline(StandardScaler(), PCA(k), LogisticRegression(max_iter=3000)), X, y, cv=3).mean()
    print(f"k={k:<3} accuracy={acc:.4f}")
```

### Example 3: PCA for compression and denoising images  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X = load_digits().data
rng = np.random.default_rng(0)
noisy = X + rng.normal(0, 4, X.shape)
pca = PCA(n_components=0.80).fit(noisy)
denoised = pca.inverse_transform(pca.transform(noisy))
print("components kept:", pca.n_components_)
print("RMSE noisy vs clean   :", np.sqrt(((noisy - X) ** 2).mean()).round(3))
print("RMSE denoised vs clean:", np.sqrt(((denoised - X) ** 2).mean()).round(3))
art = lambda v: "\n".join("".join(" .:-=+*#%@"[int(np.clip(p, 0, 16) / 16 * 9)] for p in row) for row in v.reshape(8, 8))
for title, img in [("clean", X[0]), ("noisy", noisy[0]), ("denoised", denoised[0])]:
    print(title); print(art(img))
```

## Practice

1. Plot the iris data in 2D after PCA, coloured by species.
2. Draw the scree plot (variance per component) for the wine dataset.
3. Use PCA with `whiten=True` and explain what whitening does.

---

[⬅ Day 065](../Day-065-Gaussian-Mixture-Models-and-the-EM-Algorithm/README.md) · [🏠 Home](../README.md) · [Day 067 ➡](../Day-067-t-SNE-UMAP-and-Manifold-Learning/README.md)
