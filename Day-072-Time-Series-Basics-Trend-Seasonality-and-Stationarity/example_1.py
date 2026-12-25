# Day 072 · Time Series Basics: Trend, Seasonality and Stationarity — Resampling, rolling windows, lags and differences
# Run: python example_1.py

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
