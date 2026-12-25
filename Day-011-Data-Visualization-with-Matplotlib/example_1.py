# Day 011 · Data Visualization with Matplotlib — Line plots: a training loss curve
# Run: python example_1.py

import numpy as np
import matplotlib.pyplot as plt

epochs = np.arange(1, 51)
train_loss = 2.5 * np.exp(-epochs / 10) + 0.1 + np.random.default_rng(0).normal(0, 0.02, 50)
val_loss = 2.5 * np.exp(-epochs / 10) + 0.25 + 0.004 * np.maximum(0, epochs - 25) ** 1.5

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(epochs, train_loss, label="train loss")
ax.plot(epochs, val_loss, label="validation loss", linestyle="--")
best = val_loss.argmin()
ax.axvline(epochs[best], color="gray", alpha=0.5)
ax.annotate("best epoch (stop here)", (epochs[best], val_loss[best]), xytext=(30, 1.5), arrowprops={"arrowstyle": "->"})
ax.set(title="Overfitting starts after the best epoch", xlabel="epoch", ylabel="loss")
ax.legend(); fig.tight_layout()
print("best epoch:", epochs[best])
plt.show()
