# Day 068 · Other Dimensionality Reduction: LDA, Truncated SVD, NMF and Kernel PCA

_Unsupervised Learning_

| Method | Type | Use |
|--------|------|-----|
| **LDA (Linear Discriminant Analysis)** | **supervised** | find the directions that best **separate the classes** (at most C − 1 components); also a classifier |
| **Truncated SVD** | unsupervised | sparse matrices (TF-IDF text, which is **LSA**), doesn't centre the data |
| **NMF** (Non-negative Matrix Factorization) | unsupervised | non-negative data; **parts-based**, interpretable topics and image parts |
| **Kernel PCA** | non-linear | PCA with the kernel trick (circles, moons) |
| Random projection | unsupervised | very fast, keeps distances approximately (Johnson-Lindenstrauss) |
| ICA | unsupervised | separates independent sources (the cocktail party problem) |
| Autoencoders | non-linear, neural | covered in the deep learning phase |

**PCA vs LDA**: PCA keeps the directions with the most **variance**. LDA keeps the directions that best **separate the classes**.

## Examples

### Example 1: PCA vs LDA for class separation  ([`example_1.py`](example_1.py))

```python
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
for name, reducer in [("PCA (2)", PCA(2)), ("LDA (2)", LinearDiscriminantAnalysis(n_components=2))]:
    pipe = make_pipeline(StandardScaler(), reducer, KNeighborsClassifier(5))
    print(f"{name:<8} -> KNN accuracy in 2D: {cross_val_score(pipe, X, y, cv=5).mean():.4f}")
print("LDA used as a classifier:", cross_val_score(LinearDiscriminantAnalysis(), X, y, cv=5).mean().round(4))
```

### Example 2: NMF topics and Truncated SVD (LSA) on text  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

docs = ["transformer oil temperature fault", "breaker relay protection fault trip", "solar panel inverter power output",
        "battery storage microgrid solar", "cricket match score wicket", "batsman scored century in match",
        "inverter grid solar energy", "relay fault protection scheme", "team won the cricket series"]
vec = TfidfVectorizer(); X = vec.fit_transform(docs)
words = np.array(vec.get_feature_names_out())
nmf = NMF(n_components=3, random_state=0, max_iter=1000).fit(X)
for i, comp in enumerate(nmf.components_):
    print(f"NMF topic {i}:", words[np.argsort(comp)[::-1][:4]].tolist())
lsa = TruncatedSVD(2, random_state=0).fit(X)
print("LSA explained variance:", lsa.explained_variance_ratio_.round(3), "| works directly on the sparse matrix:", X.format)
```

### Example 3: Kernel PCA on circles, and random projection  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.datasets import make_circles
from sklearn.decomposition import PCA, KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.random_projection import GaussianRandomProjection
from sklearn.metrics import pairwise_distances

X, y = make_circles(500, factor=0.3, noise=0.05, random_state=0)
for name, red in [("PCA", PCA(1)), ("KernelPCA rbf", KernelPCA(1, kernel="rbf", gamma=10))]:
    Z = red.fit_transform(X)
    print(f"{name:<14} 1 component -> linear accuracy {LogisticRegression().fit(Z, y).score(Z, y):.3f}")
Xh = np.random.default_rng(0).normal(size=(200, 5000))
Z = GaussianRandomProjection(n_components=500, random_state=0).fit_transform(Xh)
d1, d2 = pairwise_distances(Xh)[np.triu_indices(200, 1)], pairwise_distances(Z)[np.triu_indices(200, 1)]
print("random projection 5000 -> 500 dims, distance ratio mean ± sd:", (d2 / d1).mean().round(3), "±", (d2 / d1).std().round(3))
```

## Practice

1. Plot the wine data projected by PCA and by LDA side by side.
2. Use NMF on the digits dataset and look at the "parts" it learns.
3. Use FastICA to separate two mixed sine/square signals.

---

[⬅ Day 067](../Day-067-t-SNE-UMAP-and-Manifold-Learning/README.md) · [🏠 Home](../README.md) · [Day 069 ➡](../Day-069-Anomaly-Detection/README.md)
