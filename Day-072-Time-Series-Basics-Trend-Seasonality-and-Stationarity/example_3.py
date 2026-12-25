# Day 072 · Time Series Basics: Trend, Seasonality and Stationarity — Stationarity: the ADF test and ACF
# Run: python example_3.py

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
