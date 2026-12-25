# Day 072 · Time Series Basics: Trend, Seasonality and Stationarity — Decomposition with STL
# Run: python example_2.py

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
