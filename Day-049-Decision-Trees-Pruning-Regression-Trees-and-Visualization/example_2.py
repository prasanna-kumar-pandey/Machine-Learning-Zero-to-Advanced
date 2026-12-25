# Day 049 · Decision Trees: Pruning, Regression Trees and Visualization — Regression trees make step functions
# Run: python example_2.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
hour = np.sort(rng.uniform(0, 24, 300)).reshape(-1, 1)
load = 300 + 120 * np.sin((hour.ravel() - 7) / 24 * 2 * np.pi) + rng.normal(0, 20, 300)
grid = np.linspace(0, 24, 500).reshape(-1, 1)
plt.scatter(hour, load, s=8, alpha=0.4, label="data")
for d in [2, 4, 10]:
    m = DecisionTreeRegressor(max_depth=d).fit(hour, load)
    plt.plot(grid, m.predict(grid), label=f"depth {d} (R²={m.score(hour, load):.2f})")
    print(f"depth {d}: {m.get_n_leaves()} constant steps")
plt.legend(); plt.xlabel("hour"); plt.ylabel("MW"); plt.title("A regression tree predicts with step functions"); plt.show()
