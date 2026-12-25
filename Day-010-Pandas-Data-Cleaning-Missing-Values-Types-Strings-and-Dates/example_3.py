# Day 010 · Pandas Data Cleaning: Missing Values, Types, Strings and Dates — Missing value strategies compared
# Run: python example_3.py

import pandas as pd
import numpy as np

s = pd.Series([10.0, np.nan, 12.0, np.nan, np.nan, 18.0, 20.0], index=pd.date_range("2026-01-01", periods=7))
print(pd.DataFrame({
    "original": s,
    "drop": s.dropna(),
    "mean": s.fillna(s.mean()),
    "ffill": s.ffill(),
    "bfill": s.bfill(),
    "linear": s.interpolate(),
    "time": s.interpolate(method="time"),
}).round(2))
