# Day 033 · Simple Linear Regression — The same thing with scikit-learn, plus a residual plot
# Run: python example_2.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
temp = rng.uniform(15, 45, 60).reshape(-1, 1)                  # sklearn wants 2D X
load = 120 + 6.5 * temp.ravel() + rng.normal(0, 15, 60)
model = LinearRegression().fit(temp, load)
print("coef:", model.coef_.round(3), "intercept:", model.intercept_.round(3), "R²:", round(model.score(temp, load), 3))
pred = model.predict(temp)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
a1.scatter(temp, load, alpha=0.6); xs = np.linspace(15, 45, 2).reshape(-1, 1); a1.plot(xs, model.predict(xs), "r")
a1.set(title="Fitted line", xlabel="temperature °C", ylabel="load MW")
a2.scatter(pred, load - pred); a2.axhline(0, color="r"); a2.set(title="Residuals look random = good", xlabel="predicted", ylabel="residual")
fig.tight_layout(); plt.show()
