# Day 069 · Anomaly Detection

_Unsupervised Learning_

## Finding the unusual
Fraud, network intrusions, machine faults, sensor errors, rare diseases. Labels are usually **rare or missing**, so the methods are mostly unsupervised.

| Method | Idea |
|--------|------|
| Statistical (z-score, IQR) | far from the mean or median (one feature at a time) |
| Mahalanobis / Elliptic Envelope | far from a fitted Gaussian (takes correlations into account) |
| **Isolation Forest** | anomalies are **easy to isolate** with random splits (short paths) |
| **Local Outlier Factor (LOF)** | lower density than its neighbours |
| **One-Class SVM** | learns a boundary around the normal data |
| GMM / KDE density | low likelihood |
| Autoencoder | high reconstruction error (deep learning phase) |
| Time series | residuals from a forecast, rolling z-scores |

## Practical notes
- `contamination` = the expected fraction of anomalies (it sets the threshold).
- **Novelty detection**: train on clean, normal data only. **Outlier detection**: train on contaminated data.
- Evaluate with precision@k or PR-AUC if you have even a few labels.

## Examples

### Example 1: Isolation Forest, LOF, One-Class SVM and Elliptic Envelope  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

rng = np.random.default_rng(0)
normal = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 1000)
anomalies = rng.uniform(-5, 5, (40, 2))
X = np.vstack([normal, anomalies]); y = np.r_[np.zeros(1000), np.ones(40)]
models = {"IsolationForest": IsolationForest(contamination=0.04, random_state=0),
          "LOF": LocalOutlierFactor(n_neighbors=20, contamination=0.04),
          "OneClassSVM": OneClassSVM(nu=0.04, gamma=0.3),
          "EllipticEnvelope": EllipticEnvelope(contamination=0.04, random_state=0)}
for name, m in models.items():
    pred = (m.fit_predict(X) == -1).astype(int)
    print(f"{name:<17} precision={precision_score(y, pred):.3f} recall={recall_score(y, pred):.3f}")
```

### Example 2: Isolation Forest from scratch: path lengths  ([`example_2.py`](example_2.py))

```python
import numpy as np

def path_length(x, X, depth=0, max_depth=12, rng=None):
    if len(X) <= 1 or depth >= max_depth:
        return depth
    f = rng.integers(X.shape[1]); lo, hi = X[:, f].min(), X[:, f].max()
    if lo == hi:
        return depth
    split = rng.uniform(lo, hi)
    side = X[:, f] < split
    return path_length(x, X[side] if x[f] < split else X[~side], depth + 1, max_depth, rng)

rng = np.random.default_rng(0)
X = rng.normal(0, 1, (256, 2))
points = {"normal point": np.array([0.1, -0.2]), "anomaly": np.array([4.0, 4.0])}
for name, p in points.items():
    data = np.vstack([X, p])
    avg = np.mean([path_length(p, data, rng=np.random.default_rng(s)) for s in range(200)])
    print(f"{name:<13} average isolation depth = {avg:.2f}")
print("Anomalies get isolated in far fewer random splits.")
```

### Example 3: Detecting faults in transformer sensor data (a time series)  ([`example_3.py`](example_3.py))

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(3)
t = pd.date_range("2026-11-01", periods=24 * 14, freq="h")
load = 60 + 25 * np.sin((t.hour.to_numpy() - 6) / 24 * 2 * np.pi) + rng.normal(0, 3, len(t))
oil_temp = 35 + 0.4 * load + rng.normal(0, 1.5, len(t))
oil_temp[200:206] += 18                                   # a cooling-fan failure: hot oil at normal load
df = pd.DataFrame({"load": load, "oil_temp": oil_temp}, index=t)
df["roll_z"] = (df.oil_temp - df.oil_temp.rolling(24).mean()) / df.oil_temp.rolling(24).std()
df["residual"] = df.oil_temp - (35 + 0.4 * df.load)       # what physics expects vs what we measured
df["iforest"] = IsolationForest(contamination=0.02, random_state=0).fit_predict(df[["load", "oil_temp"]]) == -1
print("rolling z-score > 3 flags:", df.index[df.roll_z.abs() > 3].strftime("%d %H:00").tolist(), "<- misses it: the fault inflates the rolling std")
print("physics residual > 6°C  :", df.index[df.residual > 6].strftime("%d %H:00").tolist(), "<- domain knowledge wins")
print("Isolation Forest flags   :", df.index[df.iforest].strftime("%d %H:00").tolist()[:8])
print("true fault period        :", t[200].strftime("%d %H:00"), "to", t[205].strftime("%d %H:00"))
```

## Practice

1. Use LOF in `novelty=True` mode: train on clean data, then score new points.
2. Tune `contamination` and plot precision and recall.
3. Detect anomalies in electricity meter readings (sudden drops could mean theft).

---

[⬅ Day 068](../Day-068-Other-Dimensionality-Reduction-LDA-Truncated-SVD-NMF-and-Kernel-PCA/README.md) · [🏠 Home](../README.md) · [Day 070 ➡](../Day-070-Association-Rules-and-Market-Basket-Analysis/README.md)
