# Day 018 · Probability Distributions and the Central Limit Theorem — The normal distribution and the 68-95-99.7 rule
# Run: python example_2.py

import numpy as np
from scipy import stats

mu, sigma = 230, 5          # mains voltage readings
for k in [1, 2, 3]:
    p = stats.norm.cdf(mu + k * sigma, mu, sigma) - stats.norm.cdf(mu - k * sigma, mu, sigma)
    print(f"within ±{k}σ ({mu - k * sigma}-{mu + k * sigma} V): {p:.4f}")
print("P(voltage > 245 V) =", round(stats.norm.sf(245, mu, sigma), 5))
print("95th percentile voltage =", round(stats.norm.ppf(0.95, mu, sigma), 2))
readings = np.random.default_rng(0).normal(mu, sigma, 10_000)
z = (readings - mu) / sigma
print("share of |z| > 3 (outliers):", np.mean(np.abs(z) > 3).round(4))
