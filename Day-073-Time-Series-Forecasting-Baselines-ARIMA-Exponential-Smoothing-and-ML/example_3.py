# Day 073 · Time Series Forecasting: Baselines, ARIMA, Exponential Smoothing and ML — The ML approach: lag features + LightGBM with walk-forward validation
# Run: python example_3.py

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
