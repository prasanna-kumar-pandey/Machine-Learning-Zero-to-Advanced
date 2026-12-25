# Day 090 · Attention and Transformers — Scaled dot-product attention from scratch
# Run: python example_1.py

import numpy as np

def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True)); return e / e.sum(axis=axis, keepdims=True)

tokens = ["the", "transformer", "is", "hot", "it", "trips"]
rng = np.random.default_rng(0)
d = 8
E = rng.normal(size=(len(tokens), d))
E[4] = E[1] + rng.normal(0, 0.1, d)                          # make "it" similar to "transformer"
Wq, Wk, Wv = (np.eye(d) + rng.normal(0, 0.05, (d, d)) for _ in range(3))
Q, K, V = E @ Wq, E @ Wk, E @ Wv
weights = softmax(Q @ K.T / np.sqrt(d))
out = weights @ V
print("attention weights (row = query token):")
print("            " + " ".join(f"{t[:6]:>7}" for t in tokens))
for t, row in zip(tokens, weights):
    print(f"{t:<11} " + " ".join(f"{w:7.2f}" for w in row))
others = [j for j in range(len(tokens)) if j != 4]
print("'it' attends most to:", tokens[max(others, key=lambda j: weights[4, j])], "(not counting itself)")
mask = np.triu(np.ones((6, 6)), 1) * -1e9
print("causal (GPT-style) weights for 'is':", softmax(Q @ K.T / np.sqrt(d) + mask)[2].round(2), "<- no future tokens")
