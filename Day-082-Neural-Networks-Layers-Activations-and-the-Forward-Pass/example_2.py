# Day 082 · Neural Networks: Layers, Activations and the Forward Pass — A forward pass by hand and the parameter count
# Run: python example_2.py

import numpy as np

rng = np.random.default_rng(0)
layers = [4, 16, 8, 3]                                   # iris: 4 features -> 3 classes
params = [(rng.normal(0, np.sqrt(2 / i), (i, o)), np.zeros(o)) for i, o in zip(layers, layers[1:])]
print("parameters per layer:", [W.size + b.size for W, b in params], "| total:", sum(W.size + b.size for W, b in params))

def forward(X):
    h = X
    for i, (W, b) in enumerate(params):
        z = h @ W + b
        if i < len(params) - 1:
            h = np.maximum(0, z)                          # ReLU in the hidden layers
        else:
            e = np.exp(z - z.max(1, keepdims=True)); h = e / e.sum(1, keepdims=True)   # softmax output
        print(f"  layer {i + 1}: {tuple(z.shape)}")
    return h

X = rng.normal(size=(2, 4))
probs = forward(X)
print("output probabilities (untrained):\n", probs.round(3), "\nrows sum to", probs.sum(1))
