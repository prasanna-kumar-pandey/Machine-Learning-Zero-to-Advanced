# Day 002 · Setting Up Your ML Environment — Reproducibility with seeds
# Run: python example_2.py

import random
import numpy as np

def experiment(seed):
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)        # the recommended modern NumPy RNG
    return random.random(), np.random.rand(), rng.normal()

print("seed 42:", experiment(42))
print("seed 42:", experiment(42), "<- identical")
print("seed 7 :", experiment(7), "<- different")
