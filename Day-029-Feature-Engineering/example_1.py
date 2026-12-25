# Day 029 · Feature Engineering — Date-time and ratio features
# Run: python example_1.py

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
