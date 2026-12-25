# Day 029 · Feature Engineering

_Data Preprocessing_

## "Better features beat better algorithms"
Feature engineering means using **domain knowledge** to create inputs that make patterns easier to learn.

## Common techniques
| Type | Examples |
|------|----------|
| **Date and time** | year, month, weekday, hour, is_weekend, is_holiday, days since an event, sin/cos cycles |
| **Ratios** | price per sq ft, debt-to-income, power factor = P/S |
| **Aggregates (group stats)** | a customer's average order, the city's mean income, rolling means |
| **Lags and windows** (time series) | the load yesterday at the same hour, a 7-day moving average |
| **Interactions** | feature A × feature B |
| **Text** | length, word count, number of capital letters, has a URL |
| **Counts** | the number of transactions in the last 24 h |
| **Domain physics** | apparent power √(P² + Q²), temperature-humidity index |
| **Geo** | distance between two latitude/longitude points (haversine) |

⚠️ Aggregate features must only use data that would be **available when you predict**, so no future information. And group statistics must be computed on the training folds only.

## Examples

### Example 1: Date-time and ratio features  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
rng = np.random.default_rng(0)
df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=10, freq="37h"),
                   "area_sqft": rng.integers(600, 2500, 10), "price_lakh": rng.integers(30, 200, 10),
                   "bedrooms": rng.integers(1, 5, 10)})
df["month"] = df.timestamp.dt.month
df["weekday"] = df.timestamp.dt.dayofweek
df["is_weekend"] = (df.weekday >= 5).astype(int)
df["hour_sin"] = np.sin(2 * np.pi * df.timestamp.dt.hour / 24)
df["days_since_start"] = (df.timestamp - df.timestamp.min()).dt.days
df["price_per_sqft"] = df.price_lakh * 1e5 / df.area_sqft
df["sqft_per_bedroom"] = df.area_sqft / df.bedrooms
print(df.round(2).drop(columns="timestamp"))
```

### Example 2: Group aggregates and customer-level features  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
tx = pd.DataFrame({"customer": rng.choice(["C1", "C2", "C3", "C4"], 40),
                   "amount": rng.gamma(2, 500, 40).round(0),
                   "time": pd.date_range("2026-11-01", periods=40, freq="17h")})
feats = tx.groupby("customer").agg(n_tx=("amount", "size"), total=("amount", "sum"), avg=("amount", "mean"),
                                   max_tx=("amount", "max"), last_tx=("time", "max"))
feats["days_since_last"] = (pd.Timestamp("2026-11-30") - feats.last_tx).dt.days
print(feats.round(1))
tx["amount_vs_customer_avg"] = tx.amount / tx.groupby("customer").amount.transform("mean")
print("\nunusually large transactions (> 2.5x the customer's average):")
print(tx[tx.amount_vs_customer_avg > 2.5])
```

### Example 3: Domain features improve a model (electrical example)  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(2)
n = 1500
P = rng.uniform(1, 100, n)          # active power, kW
Q = rng.uniform(0, 80, n)           # reactive power, kVAR
V = rng.uniform(400, 440, n)        # line voltage
current = np.sqrt(P ** 2 + Q ** 2) * 1000 / (np.sqrt(3) * V) + rng.normal(0, 1, n)   # what we want to predict
raw = np.column_stack([P, Q, V])
eng = np.column_stack([P, Q, V, np.sqrt(P ** 2 + Q ** 2) / V])                        # domain feature: S/V
for name, X in [("raw P, Q, V", raw), ("+ apparent power / V", eng)]:
    lr = cross_val_score(LinearRegression(), X, current, cv=5, scoring="r2").mean()
    rf = cross_val_score(RandomForestRegressor(n_estimators=100, random_state=0), X, current, cv=5, scoring="r2").mean()
    print(f"{name:<22} Linear R²={lr:.4f} | RandomForest R²={rf:.4f}")
```

## Practice

1. Create 5 new features for the wine dataset and test whether they improve accuracy.
2. Write a haversine distance feature for latitude/longitude pairs.
3. Build lag features (t−1, t−24) and a rolling mean for an hourly load series.

---

[⬅ Day 028](../Day-028-Feature-Transformations-Log-Box-Cox-Binning-and-Polynomials/README.md) · [🏠 Home](../README.md) · [Day 030 ➡](../Day-030-Feature-Selection/README.md)
