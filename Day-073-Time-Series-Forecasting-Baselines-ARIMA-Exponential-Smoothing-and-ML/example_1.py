# Day 073 · Time Series Forecasting: Baselines, ARIMA, Exponential Smoothing and ML — Baselines and Holt-Winters
# Run: python example_1.py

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
