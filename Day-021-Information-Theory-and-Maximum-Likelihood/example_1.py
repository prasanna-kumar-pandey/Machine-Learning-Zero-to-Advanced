# Day 021 · Information Theory and Maximum Likelihood — Entropy and information gain
# Run: python example_1.py

import numpy as np

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()

for p in [[0.5, 0.5], [0.9, 0.1], [1.0, 0.0], [0.25] * 4]:
    print(f"distribution {p}: entropy = {entropy(p):.3f} bits")

# Information gain of splitting 10 emails (6 spam, 4 ham) on "contains 'free'"
parent = entropy([6 / 10, 4 / 10])
left, right = [5, 1], [1, 3]                    # [spam, ham] in each branch
child = (6 / 10) * entropy(np.array(left) / 6) + (4 / 10) * entropy(np.array(right) / 4)
print(f"parent entropy {parent:.3f}, weighted child entropy {child:.3f}, information gain = {parent - child:.3f}")
