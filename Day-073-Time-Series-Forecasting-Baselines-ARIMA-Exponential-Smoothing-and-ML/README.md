# Day 073 · Time Series Forecasting: Baselines, ARIMA, Exponential Smoothing and ML

_Special Topics_

## Always start with baselines
- **Naive**: tomorrow = today.
- **Seasonal naive**: the same hour last week.
- **Moving average**.

You'll be surprised how hard they are to beat!

## Classical models
| Model | Idea |
|-------|------|
| **ARIMA(p, d, q)** | AR (uses past values) + I (differencing) + MA (uses past errors) |
| **SARIMA** | adds seasonal (P, D, Q, s) terms |
| **Exponential smoothing (Holt-Winters)** | weighted averages of the level, trend and season |
| Prophet | trend + seasonality + holidays (`pip install prophet`) |

## The ML approach (often the best in practice)
Turn forecasting into **supervised regression** with features such as lags, rolling statistics, calendar features and weather, then use gradient boosting.

## Validating properly
**Walk-forward / TimeSeriesSplit** validation. Metrics: MAE, RMSE, MAPE, and MASE (compares against the naive forecast).

Multi-step strategies: recursive (feed predictions back in), direct (one model per horizon), or multi-output.

## Examples

### Example 1: Baselines and Holt-Winters  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

rng = np.random.default_rng(0)
idx = pd.date_range("2026-01-01", periods=24 * 42, freq="h")
y = pd.Series(300 + 60 * np.sin((idx.hour.to_numpy() - 7) / 24 * 2 * np.pi) + 25 * (idx.dayofweek.to_numpy() < 5) + rng.normal(0, 10, len(idx)), index=idx)
train, test = y[:-48], y[-48:]
mae = lambda f: np.mean(np.abs(test.values - np.asarray(f)))
forecasts = {"naive (last value)": np.repeat(train.iloc[-1], 48),
             "seasonal naive (same hour yesterday)": train.iloc[-24:].tolist() * 2,
             "seasonal naive (same hour last week)": train.iloc[-168:-120].values,
             "Holt-Winters (24h season)": ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=24).fit().forecast(48)}
for name, f in forecasts.items():
    print(f"{name:<38} MAE = {mae(f):6.2f} MW")
```

### Example 2: ARIMA and SARIMA with statsmodels  ([`example_2.py`](example_2.py))

```python
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1)
n = 120
e = rng.normal(0, 1, n); y = np.zeros(n)
for t in range(2, n):
    y[t] = 0.6 * y[t - 1] - 0.2 * y[t - 2] + e[t] + 0.4 * e[t - 1]       # an ARMA(2, 1) process
series = pd.Series(y + 50, index=pd.date_range("2016-01", periods=n, freq="MS"))
train, test = series[:-12], series[-12:]
for order in [(1, 0, 0), (2, 0, 1), (5, 1, 0)]:
    m = ARIMA(train, order=order).fit()
    f = m.forecast(12)
    print(f"ARIMA{order}: AIC={m.aic:7.1f}  test MAE={np.mean(np.abs(f.values - test.values)):.3f}")
best = ARIMA(train, order=(2, 0, 1)).fit()
print("estimated AR coefficients:", best.arparams.round(2), "(the truth is [0.6, -0.2]) | MA:", best.maparams.round(2))
fc = best.get_forecast(3)
print(pd.DataFrame({"forecast": fc.predicted_mean, "lower": fc.conf_int().iloc[:, 0], "upper": fc.conf_int().iloc[:, 1]}).round(2))
```

### Example 3: The ML approach: lag features + LightGBM with walk-forward validation  ([`example_3.py`](example_3.py))

```python
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit

rng = np.random.default_rng(2)
idx = pd.date_range("2025-06-01", periods=24 * 120, freq="h")
temp = 30 + 6 * np.sin((idx.hour.to_numpy() - 14) / 24 * 2 * np.pi) + rng.normal(0, 2, len(idx))
load = 250 + 4 * temp + 50 * np.sin((idx.hour.to_numpy() - 8) / 24 * 2 * np.pi) + 30 * (idx.dayofweek.to_numpy() < 5) + rng.normal(0, 8, len(idx))
df = pd.DataFrame({"load": load, "temp": temp}, index=idx)
df["hour"], df["dow"] = idx.hour, idx.dayofweek
for lag in [24, 48, 168]:
    df[f"lag_{lag}"] = df.load.shift(lag)
df["roll_mean_24"] = df.load.shift(24).rolling(24).mean()
df = df.dropna()
X, y = df.drop(columns="load"), df.load
maes, naive = [], []
for tr, te in TimeSeriesSplit(n_splits=4, test_size=24 * 7).split(X):
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, verbose=-1).fit(X.iloc[tr], y.iloc[tr])
    maes.append(np.mean(np.abs(m.predict(X.iloc[te]) - y.iloc[te])))
    naive.append(np.mean(np.abs(X.lag_168.iloc[te] - y.iloc[te])))
print("walk-forward MAE per fold (LightGBM):", np.round(maes, 2))
print("seasonal-naive MAE per fold        :", np.round(naive, 2))
print(f"improvement over the baseline: {100 * (1 - np.mean(maes) / np.mean(naive)):.1f}%")
```

## Practice

1. Forecast the next 24 hours recursively with a 1-hour-lag model.
2. Add holiday and weather features and measure how much each helps.
3. Compute MASE for each model in Example 1.

---

[⬅ Day 072](../Day-072-Time-Series-Basics-Trend-Seasonality-and-Stationarity/README.md) · [🏠 Home](../README.md) · [Day 074 ➡](../Day-074-Recommender-Systems/README.md)
