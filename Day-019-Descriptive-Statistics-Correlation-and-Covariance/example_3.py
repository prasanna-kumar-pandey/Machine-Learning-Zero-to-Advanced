# Day 019 · Descriptive Statistics, Correlation and Covariance — Anscombe's quartet
# Run: python example_3.py

import numpy as np
import matplotlib.pyplot as plt

# The quartet data, typed in so it works offline
x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
ys = {"I": [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
      "II": [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
      "III": [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]}
x4 = [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8]
y4 = [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]
fig, axes = plt.subplots(1, 4, figsize=(14, 3))
for ax, (name, y), xs in zip(axes, list(ys.items()) + [("IV", y4)], [x, x, x, x4]):
    print(f"{name:<3} mean_y={np.mean(y):.2f} var_y={np.var(y, ddof=1):.2f} r={np.corrcoef(xs, y)[0, 1]:.3f}")
    ax.scatter(xs, y); ax.set_title(f"Dataset {name}")
fig.suptitle("Same statistics, completely different data -> always plot!"); fig.tight_layout()
plt.show()
