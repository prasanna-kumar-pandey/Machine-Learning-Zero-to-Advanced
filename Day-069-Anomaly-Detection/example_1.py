# Day 069 · Anomaly Detection — Isolation Forest, LOF, One-Class SVM and Elliptic Envelope
# Run: python example_1.py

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
