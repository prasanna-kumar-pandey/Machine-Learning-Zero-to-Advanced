# Day 089 · Recurrent Neural Networks and LSTMs for Sequences — An RNN cell from scratch
# Run: python example_1.py

import numpy as np

rng = np.random.default_rng(0)
seq = rng.normal(size=(6, 3))                  # 6 time steps, 3 features
Wx, Wh, b = rng.normal(0, 0.5, (3, 4)), rng.normal(0, 0.5, (4, 4)), np.zeros(4)
h = np.zeros(4)
for t, x in enumerate(seq):
    h = np.tanh(x @ Wx + h @ Wh + b)
    print(f"t={t}: hidden state = {h.round(3)}")
print("The final hidden state summarises the whole sequence; the same weights are reused at every step.")
