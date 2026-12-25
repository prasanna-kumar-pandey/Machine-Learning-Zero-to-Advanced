# Day 073 · Time Series Forecasting: Baselines, ARIMA, Exponential Smoothing and ML — ARIMA and SARIMA with statsmodels
# Run: python example_2.py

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
