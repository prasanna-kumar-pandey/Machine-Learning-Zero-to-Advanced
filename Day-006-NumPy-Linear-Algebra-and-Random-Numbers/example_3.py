# Day 006 · NumPy Linear Algebra and Random Numbers — Random sampling for ML tasks
# Run: python example_3.py

import numpy as np

rng = np.random.default_rng(7)
W = rng.normal(0, np.sqrt(2 / 64), size=(64, 32))         # He initialisation for a neural layer
print("weights:", W.shape, "mean", W.mean().round(4), "std", W.std().round(4))
data = rng.normal(50, 10, size=1000)
boot_means = [rng.choice(data, size=len(data), replace=True).mean() for _ in range(500)]
print("bootstrap 95% CI of the mean:", np.percentile(boot_means, [2.5, 97.5]).round(2))
print("coin flips:", rng.binomial(1, 0.5, 10), "| faults per day (Poisson λ=2):", rng.poisson(2, 7))
idx = rng.choice(10, size=3, replace=False)
print("random sample of 3 indices without replacement:", idx)
