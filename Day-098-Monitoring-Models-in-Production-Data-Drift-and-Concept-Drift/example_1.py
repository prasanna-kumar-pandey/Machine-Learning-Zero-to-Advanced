# Day 098 · Monitoring Models in Production: Data Drift and Concept Drift — PSI and the KS test for drift detection
# Run: python example_1.py

import numpy as np
from scipy import stats

def psi(expected, actual, bins=10):
    edges = np.percentile(expected, np.linspace(0, 100, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return np.sum((a - e) * np.log(a / e))

rng = np.random.default_rng(0)
train_temp = rng.normal(30, 5, 5000)
for name, live in [("same month next year", rng.normal(30, 5, 2000)), ("slightly warmer", rng.normal(32, 5, 2000)),
                   ("heatwave", rng.normal(38, 6, 2000))]:
    p = psi(train_temp, live); ks = stats.ks_2samp(train_temp, live)
    level = "stable" if p < 0.1 else "moderate" if p < 0.25 else "SIGNIFICANT -> retrain"
    print(f"{name:<21} PSI={p:.3f} ({level:<22}) KS p-value={ks.pvalue:.4f}")
