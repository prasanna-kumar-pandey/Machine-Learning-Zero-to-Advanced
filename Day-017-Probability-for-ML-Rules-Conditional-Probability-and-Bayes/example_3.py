# Day 017 · Probability for ML: Rules, Conditional Probability and Bayes — Expectation and variance of random variables
# Run: python example_3.py

import numpy as np

values = np.array([0, 1, 2, 3])
probs = np.array([0.5, 0.3, 0.15, 0.05])        # faults per day on a feeder
E = (values * probs).sum()
Var = ((values - E) ** 2 * probs).sum()
print(f"E[X] = {E}, Var(X) = {Var:.3f}, SD = {np.sqrt(Var):.3f}")
sim = np.random.default_rng(1).choice(values, size=100_000, p=probs)
print(f"simulated mean = {sim.mean():.3f}, var = {sim.var():.3f}")
print("E[aX + b] = aE[X] + b:", 3 * E + 2, "≈", (3 * sim + 2).mean().round(3))
