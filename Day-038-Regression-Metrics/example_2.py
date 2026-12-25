# Day 038 · Regression Metrics — How one big error changes each metric
# Run: python example_2.py

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

y = np.full(10, 100.0) + np.arange(10)
good = y + np.array([2, -3, 1, -2, 3, -1, 2, -2, 1, -1])
one_bad = good.copy(); one_bad[0] += 40
for name, p in [("small errors", good), ("one big miss", one_bad)]:
    print(f"{name:<13} MAE={mean_absolute_error(y, p):6.2f}  RMSE={root_mean_squared_error(y, p):6.2f}  R²={r2_score(y, p):7.3f}")
print("RMSE jumps much more than MAE: it punishes large errors.")
