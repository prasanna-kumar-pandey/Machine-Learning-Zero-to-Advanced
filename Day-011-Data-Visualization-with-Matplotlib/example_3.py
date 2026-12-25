# Day 011 · Data Visualization with Matplotlib — Heatmaps with imshow and confidence bands
# Run: python example_3.py

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
corr = np.corrcoef(rng.normal(size=(5, 200)) + rng.normal(size=200) * np.array([[1], [0.8], [0], [-0.6], [0.3]]))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
im = ax1.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
for i in range(5):
    for j in range(5):
        ax1.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax1); ax1.set_title("Correlation heatmap")

hours = np.arange(24)
mean = 300 + 80 * np.sin((hours - 6) / 24 * 2 * np.pi)
ax2.plot(hours, mean, label="forecast")
ax2.fill_between(hours, mean - 30, mean + 30, alpha=0.3, label="95% interval")
ax2.set(title="Load forecast with uncertainty", xlabel="hour", ylabel="MW"); ax2.legend()
fig.tight_layout()
print("correlation of feature 0 and 1:", corr[0, 1].round(2))
plt.show()
