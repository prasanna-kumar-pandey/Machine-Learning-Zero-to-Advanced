# Day 083 · Backpropagation: A Neural Network from Scratch in NumPy — Why weight initialisation matters
# Run: python example_3.py

import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 256))
for name, scale in [("too small (0.01)", lambda n: 0.01), ("too large (1.0)", lambda n: 1.0), ("He init sqrt(2/n)", lambda n: np.sqrt(2 / n))]:
    h = X
    stds = []
    for layer in range(10):
        W = rng.normal(0, scale(256), (256, 256))
        h = np.maximum(0, h @ W)
        stds.append(h.std())
    print(f"{name:<18} activation std per layer: {np.array(stds)[[0, 3, 6, 9]].round(4)}")
print("Too small -> the signal vanishes to 0. Too large -> it explodes. He init keeps it stable.")
