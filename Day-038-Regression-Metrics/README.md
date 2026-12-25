# Day 038 · Regression Metrics

_Regression_

| Metric | Formula | Notes |
|--------|---------|-------|
| **MAE** | mean\|y − ŷ\| | in the target's units; robust to outliers |
| **MSE** | mean(y − ŷ)² | punishes big errors heavily; used as a loss |
| **RMSE** | √MSE | in the target's units; the most common |
| **R²** | 1 − SS_res/SS_tot | the share of variance explained (can be negative!) |
| **Adjusted R²** | 1 − (1 − R²)(n − 1)/(n − p − 1) | penalises adding useless features |
| **MAPE** | mean\|(y − ŷ)/y\| × 100 | a percentage; breaks when y ≈ 0 |
| sMAPE | symmetric version | used in forecasting |
| **RMSLE** | RMSE of log(1 + y) | relative errors; for targets that grow exponentially (prices) |
| Max error | max\|y − ŷ\| | the worst case |
| Huber / Quantile loss | | for robustness or prediction intervals |

## Which one to use?
- The business thinks in **units** → MAE or RMSE.
- The business thinks in **percentages** → MAPE.
- Big errors are very costly → RMSE.
- Always compare against a **baseline** (predict the mean or median). `DummyRegressor` does this.

## Examples

### Example 1: Every metric, by hand and with sklearn  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: How one big error changes each metric  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

y = np.full(10, 100.0) + np.arange(10)
good = y + np.array([2, -3, 1, -2, 3, -1, 2, -2, 1, -1])
one_bad = good.copy(); one_bad[0] += 40
for name, p in [("small errors", good), ("one big miss", one_bad)]:
    print(f"{name:<13} MAE={mean_absolute_error(y, p):6.2f}  RMSE={root_mean_squared_error(y, p):6.2f}  R²={r2_score(y, p):7.3f}")
print("RMSE jumps much more than MAE: it punishes large errors.")
```

### Example 3: Always compare against a baseline  ([`example_3.py`](example_3.py))

```python
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate

X, y = load_diabetes(return_X_y=True)
for name, m in [("baseline (mean)", DummyRegressor()), ("baseline (median)", DummyRegressor(strategy="median")),
                ("Ridge", Ridge()), ("RandomForest", RandomForestRegressor(random_state=0))]:
    s = cross_validate(m, X, y, cv=5, scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"])
    print(f"{name:<18} MAE={-s['test_neg_mean_absolute_error'].mean():6.1f}  RMSE={-s['test_neg_root_mean_squared_error'].mean():6.1f}  R²={s['test_r2'].mean():6.3f}")
```

## Practice

1. Write RMSLE yourself and compare it with `root_mean_squared_log_error`.
2. Find a case where R² is negative.
3. Which metric would you report to a power utility for a load forecast? Why?

---

[⬅ Day 037](../Day-037-Regularization-Ridge-Lasso-and-ElasticNet/README.md) · [🏠 Home](../README.md) · [Day 039 ➡](../Day-039-The-Bias-Variance-Trade-off-and-Learning-Curves/README.md)
