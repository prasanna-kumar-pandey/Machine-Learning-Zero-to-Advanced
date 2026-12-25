# Day 038 · Regression Metrics — Every metric, by hand and with sklearn
# Run: python example_1.py

import numpy as np
from sklearn import metrics as M

y = np.array([300, 320, 280, 450, 500, 310.0])
p = np.array([310, 300, 290, 420, 560, 305.0])
n, k = len(y), 2
r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
manual = {"MAE": np.abs(y - p).mean(), "MSE": ((y - p) ** 2).mean(), "RMSE": np.sqrt(((y - p) ** 2).mean()),
          "R2": r2, "Adj R2": 1 - (1 - r2) * (n - 1) / (n - k - 1), "MAPE %": (np.abs((y - p) / y)).mean() * 100}
lib = {"MAE": M.mean_absolute_error(y, p), "MSE": M.mean_squared_error(y, p), "RMSE": M.root_mean_squared_error(y, p),
       "R2": M.r2_score(y, p), "MAPE %": M.mean_absolute_percentage_error(y, p) * 100}
for k_, v in manual.items():
    print(f"{k_:<7} manual={v:9.3f}  sklearn={lib.get(k_, float('nan')):9.3f}")
