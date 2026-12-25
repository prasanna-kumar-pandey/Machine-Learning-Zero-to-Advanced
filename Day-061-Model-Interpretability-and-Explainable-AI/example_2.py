# Day 061 · Model Interpretability and Explainable AI — SHAP values from scratch (exact Shapley for a small model)
# Run: python example_2.py

import itertools
import math
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor

data = load_diabetes()
feats = [2, 3, 8, 0]                                    # bmi, bp, s5, age
X = data.data[:, feats]; names = [data.feature_names[i] for i in feats]
model = RandomForestRegressor(n_estimators=100, random_state=0).fit(X, data.target)
background = X.mean(axis=0)
x = X[0]

def value(subset):
    z = background.copy(); z[list(subset)] = x[list(subset)]
    return model.predict(z.reshape(1, -1))[0]

M = len(feats); phi = np.zeros(M)
for i in range(M):
    others = [j for j in range(M) if j != i]
    for r in range(M):
        for S in itertools.combinations(others, r):
            weight = math.factorial(len(S)) * math.factorial(M - len(S) - 1) / math.factorial(M)
            phi[i] += weight * (value(S + (i,)) - value(S))
print("base value (everything at its average):", round(value(()), 2))
for n, p in sorted(zip(names, phi), key=lambda t: -abs(t[1])):
    print(f"  {n:<4} contributes {p:+7.2f}")
print("base + sum(SHAP) =", round(value(()) + phi.sum(), 2), "| actual prediction =", round(value(tuple(range(M))), 2))
