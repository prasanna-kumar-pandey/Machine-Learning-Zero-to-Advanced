# Day 033 · Simple Linear Regression — When a straight line is wrong: patterns in the residuals
# Run: python example_3.py

import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(1)
x = rng.uniform(0, 10, 100).reshape(-1, 1)
y = 2 + 0.8 * x.ravel() ** 2 + rng.normal(0, 3, 100)         # the truth is a curve
m = LinearRegression().fit(x, y)
res = y - m.predict(x)
order = np.argsort(x.ravel())
chunks = np.array_split(res[order], 5)
print("R² =", round(m.score(x, y), 3), "(looks OK...)")
print("mean residual by x-range:", [round(float(c.mean()), 1) for c in chunks])
print("-> residuals are + at the ends and − in the middle: a U-shape means the model is missing a curve")
