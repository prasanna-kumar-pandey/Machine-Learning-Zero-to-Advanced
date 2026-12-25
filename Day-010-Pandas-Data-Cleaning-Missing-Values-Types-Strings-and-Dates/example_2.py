# Day 010 · Pandas Data Cleaning: Missing Values, Types, Strings and Dates — Date features and binning
# Run: python example_2.py

import pandas as pd
import numpy as np

ts = pd.DataFrame({"time": pd.date_range("2026-11-20", periods=8, freq="13h"),
                   "load_mw": [310, 355, 298, 402, 380, 290, 315, 420]})
ts["hour"] = ts["time"].dt.hour
ts["day_name"] = ts["time"].dt.day_name()
ts["is_weekend"] = ts["time"].dt.dayofweek >= 5
ts["period"] = pd.cut(ts["hour"], bins=[-1, 5, 11, 17, 23], labels=["night", "morning", "afternoon", "evening"])
ts["level"] = np.select([ts.load_mw > 400, ts.load_mw > 330], ["peak", "high"], default="normal")
ts["load_change"] = ts["load_mw"].diff()
print(ts)
