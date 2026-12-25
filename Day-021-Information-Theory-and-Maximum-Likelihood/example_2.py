# Day 021 · Information Theory and Maximum Likelihood — Cross-entropy loss and KL divergence
# Run: python example_2.py

import numpy as np
from scipy.stats import entropy as kl
from sklearn.metrics import log_loss

y = np.array([1, 0, 1, 1])
for name, p in [("good", [0.9, 0.1, 0.8, 0.95]), ("unsure", [0.6, 0.4, 0.55, 0.6]), ("confidently wrong", [0.1, 0.9, 0.2, 0.05])]:
    p = np.array(p)
    manual = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    print(f"{name:<18} log loss = {manual:.4f} (sklearn {log_loss(y, p):.4f})")
P = np.array([0.7, 0.2, 0.1]); Q = np.array([0.5, 0.3, 0.2])
print(f"KL(P||Q) = {kl(P, Q):.4f}, KL(Q||P) = {kl(Q, P):.4f} -> not symmetric")
