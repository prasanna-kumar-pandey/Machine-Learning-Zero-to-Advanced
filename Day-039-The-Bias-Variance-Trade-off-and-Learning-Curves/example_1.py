# Day 039 · The Bias-Variance Trade-off and Learning Curves — Measuring bias and variance by simulation
# Run: python example_1.py

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
f = lambda x: np.sin(3 * x)
x_test = np.linspace(-1, 1, 50)
for name, make in [("Linear (simple)", LinearRegression), ("Tree depth=2", lambda: DecisionTreeRegressor(max_depth=2)),
                   ("Tree depth=None", DecisionTreeRegressor)]:
    preds = []
    for _ in range(200):                                  # 200 different training sets
        x = rng.uniform(-1, 1, 40); y = f(x) + rng.normal(0, 0.3, 40)
        preds.append(make().fit(x.reshape(-1, 1), y).predict(x_test.reshape(-1, 1)))
    preds = np.array(preds)
    bias2 = ((preds.mean(axis=0) - f(x_test)) ** 2).mean()
    var = preds.var(axis=0).mean()
    print(f"{name:<16} bias²={bias2:.4f}  variance={var:.4f}  total={bias2 + var + 0.09:.4f}")
