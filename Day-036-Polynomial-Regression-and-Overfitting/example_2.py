# Day 036 · Polynomial Regression and Overfitting — Seeing underfitting and overfitting
# Run: python example_2.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 1, 20)).reshape(-1, 1)
y = np.sin(2 * np.pi * X.ravel()) + rng.normal(0, 0.2, 20)
grid = np.linspace(0, 1, 300).reshape(-1, 1)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
for ax, d, title in zip(axes, [1, 4, 15], ["underfit (degree 1)", "good fit (degree 4)", "overfit (degree 15)"]):
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(X, y)
    ax.scatter(X, y); ax.plot(grid, np.clip(m.predict(grid), -2, 2), "r"); ax.plot(grid, np.sin(2 * np.pi * grid), "g--", alpha=0.5)
    ax.set_title(title); ax.set_ylim(-2, 2)
fig.tight_layout(); print("green = truth, red = model"); plt.show()
