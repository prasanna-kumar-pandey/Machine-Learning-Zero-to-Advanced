# Day 019 · Descriptive Statistics, Correlation and Covariance — Pearson vs Spearman and correlation is not everything
# Run: python example_2.py

import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
x = rng.uniform(-3, 3, 200)
cases = {
    "linear":             2 * x + rng.normal(0, 1, 200),
    "monotonic (exp)":    np.exp(x) + rng.normal(0, 0.5, 200),
    "quadratic":          x ** 2 + rng.normal(0, 0.3, 200),
    "noise":              rng.normal(0, 1, 200),
}
for name, y in cases.items():
    print(f"{name:<18} pearson={stats.pearsonr(x, y)[0]:+.2f}  spearman={stats.spearmanr(x, y)[0]:+.2f}")
print("quadratic: r ≈ 0 even though y depends strongly on x!")
print("covariance matrix:\n", np.cov(x, cases["linear"]).round(2))
