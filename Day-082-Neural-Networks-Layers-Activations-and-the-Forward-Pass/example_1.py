# Day 082 · Neural Networks: Layers, Activations and the Forward Pass — The activation functions and their gradients
# Run: python example_1.py

import numpy as np

z = np.array([-5.0, -1.0, 0.0, 1.0, 5.0])
sig = 1 / (1 + np.exp(-z))
acts = {
    "sigmoid": (sig, sig * (1 - sig)),
    "tanh": (np.tanh(z), 1 - np.tanh(z) ** 2),
    "relu": (np.maximum(0, z), (z > 0).astype(float)),
    "leaky_relu": (np.where(z > 0, z, 0.01 * z), np.where(z > 0, 1, 0.01)),
    "gelu": (0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3))), None),
}
print("z =", z)
for name, (val, grad) in acts.items():
    print(f"{name:<11} f(z)={np.round(val, 3)}", f"f'(z)={np.round(grad, 3)}" if grad is not None else "")
print("At z = ±5 the sigmoid's gradient is about 0.007: that's the vanishing-gradient problem")
