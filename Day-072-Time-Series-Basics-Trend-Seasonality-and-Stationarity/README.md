# Day 072 · Time Series Basics: Trend, Seasonality and Stationarity

_Special Topics_

## What makes time series special
The observations are **ordered and dependent**: today's load depends on yesterday's. So **never shuffle** the data, and always validate on the **future**.

## Components
`y = Trend + Seasonality + Cycles + Noise` (additive), or a product of them (multiplicative).
- **Trend**: the long-term rise or fall.
- **Seasonality**: patterns with a fixed period (daily, weekly, yearly).
- **Noise**: what's left over.

## Tools
| Tool | Purpose |
|------|---------|
| `resample`, `rolling`, `shift`, `diff` | aggregate, smooth, lag and difference the series |
| `seasonal_decompose` / **STL** | split the series into its components |
| **ACF / PACF** | autocorrelation at each lag (helps choose ARIMA orders) |
| **ADF test** | is the series stationary? (p < 0.05 means stationary) |

## Stationarity
A **stationary** series has a constant mean and variance over time. Classical models (ARIMA) need it. To get there, use **differencing** (`diff()`), a log transform, or remove the trend and seasonality.

## Examples

### Example 1: Resampling, rolling windows, lags and differences  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
idx = pd.date_range("2025-01-01", periods=24 * 60, freq="h")
hour, doy = idx.hour.to_numpy(), idx.dayofyear.to_numpy()
load = 300 + 0.05 * np.arange(len(idx)) + 60 * np.sin((hour - 7) / 24 * 2 * np.pi) + 20 * (idx.dayofweek < 5) + rng.normal(0, 8, len(idx))
s = pd.Series(load, index=idx, name="load_mw")
print("daily mean (first 3):\n", s.resample("D").mean().head(3).round(1))
print("weekly max (first 2):\n", s.resample("W").max().head(2).round(1))
df = pd.DataFrame({"load": s, "lag_1h": s.shift(1), "lag_24h": s.shift(24), "roll_24h_mean": s.rolling(24).mean(), "diff_24h": s.diff(24)})
print(df.iloc[24:27].round(1))
```

### Example 2: Decomposition with STL  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

rng = np.random.default_rng(1)
idx = pd.date_range("2022-01-01", periods=36, freq="MS")
months = np.arange(36)
sales = 100 + 2.5 * months + 25 * np.sin(2 * np.pi * months / 12) + rng.normal(0, 5, 36)
res = STL(pd.Series(sales, index=idx), period=12).fit()
out = pd.DataFrame({"observed": sales, "trend": res.trend, "seasonal": res.seasonal, "resid": res.resid}, index=idx).round(1)
print(out.head(6))
print("trend change per month ≈", round((res.trend.iloc[-1] - res.trend.iloc[0]) / 35, 2), "| seasonal amplitude ≈", round(res.seasonal.max(), 1))
```

### Example 3: Stationarity: the ADF test and ACF  ([`example_3.py`](example_3.py))

```python
import numpy as np
from statsmodels.tsa.stattools import adfuller, acf

rng = np.random.default_rng(2)
random_walk = np.cumsum(rng.normal(0, 1, 500))           # non-stationary
white_noise = rng.normal(0, 1, 500)
seasonal = np.sin(np.arange(500) * 2 * np.pi / 24) * 5 + rng.normal(0, 1, 500)
for name, x in [("random walk", random_walk), ("its first difference", np.diff(random_walk)), ("white noise", white_noise)]:
    p = adfuller(x)[1]
    print(f"{name:<21} ADF p={p:.4f} -> {'stationary' if p < 0.05 else 'NOT stationary'}")
a = acf(seasonal, nlags=48)
print("ACF of the hourly seasonal series at lags 1, 12, 24, 48:", a[[1, 12, 24, 48]].round(2), "-> a peak at 24 = a daily cycle")
```

## Practice

1. Plot the daily and weekly load patterns with groupby(hour) and groupby(weekday).
2. Make a series stationary with log + seasonal differencing and confirm it with ADF.
3. Plot the ACF and PACF with `statsmodels.graphics.tsaplots`.

---

[⬅ Day 071](../Day-071-Semi-Supervised-and-Self-Training/README.md) · [🏠 Home](../README.md) · [Day 073 ➡](../Day-073-Time-Series-Forecasting-Baselines-ARIMA-Exponential-Smoothing-and-ML/README.md)
