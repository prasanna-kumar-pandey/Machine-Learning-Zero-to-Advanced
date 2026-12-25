# Day 017 · Probability for ML: Rules, Conditional Probability and Bayes — Simulating probability rules
# Run: python example_1.py

import numpy as np

rng = np.random.default_rng(0)
n = 200_000
die1, die2 = rng.integers(1, 7, n), rng.integers(1, 7, n)
A = (die1 + die2) == 7
B = die1 == 3
print(f"P(sum=7) ≈ {A.mean():.4f} (exact 1/6 = {1/6:.4f})")
print(f"P(die1=3) ≈ {B.mean():.4f}")
print(f"P(sum=7 | die1=3) ≈ {A[B].mean():.4f} (exact 1/6)")
print(f"P(A and B) ≈ {(A & B).mean():.4f} vs P(A)P(B) = {A.mean() * B.mean():.4f} -> independent")
C = (die1 + die2) >= 10
print(f"P(sum≥10 | die1=3) = {C[B].mean():.4f} vs P(sum≥10) = {C.mean():.4f} -> NOT independent")
