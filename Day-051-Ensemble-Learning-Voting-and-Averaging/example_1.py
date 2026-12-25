# Day 051 · Ensemble Learning: Voting and Averaging — Why ensembles work: the maths of a majority vote
# Run: python example_1.py

from math import comb

def majority_accuracy(n_models, p):
    """P(the majority is correct) when each independent model is correct with probability p."""
    return sum(comb(n_models, k) * p ** k * (1 - p) ** (n_models - k) for k in range(n_models // 2 + 1, n_models + 1))

for n in [1, 3, 11, 51, 101]:
    print(f"{n:>3} independent models at 60% accuracy each -> ensemble {majority_accuracy(n, 0.6):.3f}")
print("The catch: real models make CORRELATED mistakes, so the gain is smaller. Diversity is the key.")
