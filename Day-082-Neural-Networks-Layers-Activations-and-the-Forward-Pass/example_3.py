# Day 082 · Neural Networks: Layers, Activations and the Forward Pass — How depth and width change what a network can fit
# Run: python example_3.py

import numpy as np
from sklearn.neural_network import MLPRegressor

rng = np.random.default_rng(1)
X = np.linspace(-3, 3, 400).reshape(-1, 1)
y = np.sin(2 * X).ravel() + 0.3 * np.cos(7 * X).ravel()
for hidden in [(2,), (8,), (64,), (16, 16), (32, 32, 32)]:
    m = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", max_iter=5000, random_state=0).fit(X, y)
    n_params = sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_)
    print(f"hidden={str(hidden):<14} params={n_params:<5} R²={m.score(X, y):.4f}")
