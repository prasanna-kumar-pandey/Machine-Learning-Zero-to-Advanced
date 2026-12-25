# Day 025 · Outlier Detection and Treatment

_Data Preprocessing_

## What's an outlier?
A value that is far from the others. It might be an **error** (a typo, a sensor glitch) or a **real, rare event** (fraud, a fault). **Know which one it is before you remove it!**

## Detection methods
| Method | Rule |
|--------|------|
| **Z-score** | \|z\| > 3 (assumes roughly normal data) |
| **IQR (Tukey's fences)** | below Q1 − 1.5·IQR or above Q3 + 1.5·IQR (robust) |
| Modified Z (MAD) | robust z based on the median |
| Visual | box plots, scatter plots |
| Model-based | Isolation Forest, LOF (multivariate, see the anomaly-detection day) |

## Treatment
- **Remove** it (when it's clearly an error).
- **Cap or winsorise** it (clip to the 1st and 99th percentiles).
- **Transform** the feature (log, Box-Cox) to reduce skew.
- Use **robust models** or losses (trees, Huber, RobustScaler).
- **Keep it** if it's the signal you're looking for (fraud detection!).

## Examples

### Example 1: Z-score vs IQR vs MAD  ([`example_1.py`](example_1.py))

```python
import numpy as np

rng = np.random.default_rng(0)
x = np.concatenate([rng.normal(50, 5, 200), [95, 110, 5, -20]])
z = (x - x.mean()) / x.std()
q1, q3 = np.percentile(x, [25, 75]); iqr = q3 - q1
mad = np.median(np.abs(x - np.median(x)))
mz = 0.6745 * (x - np.median(x)) / mad
print("Z-score |z|>3 :", np.sort(x[np.abs(z) > 3]).round(1))
print("IQR fences    :", np.sort(x[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)]).round(1))
print("Modified Z>3.5:", np.sort(x[np.abs(mz) > 3.5]).round(1))
print("the mean is pulled by the outliers:", x.mean().round(2), "| median:", np.median(x).round(2))
```

### Example 2: Treatment: removal, capping and log transform  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(1)
income = pd.Series(np.exp(rng.normal(10.5, 0.6, 1000)))       # log-normal incomes
print(f"raw:        skew={income.skew():6.2f}  max={income.max():12,.0f}")
capped = income.clip(*income.quantile([0.01, 0.99]))
print(f"winsorised: skew={capped.skew():6.2f}  max={capped.max():12,.0f}")
logged = np.log1p(income)
print(f"log1p:      skew={logged.skew():6.2f}")
q1, q3 = income.quantile([0.25, 0.75])
kept = income[(income >= q1 - 1.5 * (q3 - q1)) & (income <= q3 + 1.5 * (q3 - q1))]
print(f"IQR removal kept {len(kept)}/{len(income)} rows")
print("winsorize from scipy:", stats.mstats.winsorize(income.values, limits=[0.01, 0.01]).max().round(0))
```

### Example 3: The effect of outliers on linear regression vs robust regression  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.linear_model import LinearRegression, HuberRegressor, RANSACRegressor

rng = np.random.default_rng(2)
X = rng.uniform(0, 10, (50, 1))
y = 3 * X.ravel() + 5 + rng.normal(0, 1, 50)
y[:4] = [80, 90, 85, 95]                         # sensor glitches
for name, m in [("OLS", LinearRegression()), ("Huber", HuberRegressor()), ("RANSAC", RANSACRegressor(random_state=0))]:
    m.fit(X, y)
    est = m.estimator_ if name == "RANSAC" else m
    print(f"{name:<7} slope={est.coef_[0]:.2f} intercept={est.intercept_:.2f}  (truth: 3, 5)")
```

## Practice

1. Detect the outliers in each feature of the diabetes data with the IQR rule and count them.
2. Compare a model's RMSE with and without winsorising the target.
3. Give 3 examples where outliers are the most important data, not noise.

---

[⬅ Day 024](../Day-024-Handling-Missing-Values/README.md) · [🏠 Home](../README.md) · [Day 026 ➡](../Day-026-Encoding-Categorical-Variables/README.md)
