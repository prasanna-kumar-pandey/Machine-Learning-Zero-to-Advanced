# Day 069 · Anomaly Detection — Detecting faults in transformer sensor data (a time series)
# Run: python example_3.py

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(3)
t = pd.date_range("2026-11-01", periods=24 * 14, freq="h")
load = 60 + 25 * np.sin((t.hour.to_numpy() - 6) / 24 * 2 * np.pi) + rng.normal(0, 3, len(t))
oil_temp = 35 + 0.4 * load + rng.normal(0, 1.5, len(t))
oil_temp[200:206] += 18                                   # a cooling-fan failure: hot oil at normal load
df = pd.DataFrame({"load": load, "oil_temp": oil_temp}, index=t)
df["roll_z"] = (df.oil_temp - df.oil_temp.rolling(24).mean()) / df.oil_temp.rolling(24).std()
df["residual"] = df.oil_temp - (35 + 0.4 * df.load)       # what physics expects vs what we measured
df["iforest"] = IsolationForest(contamination=0.02, random_state=0).fit_predict(df[["load", "oil_temp"]]) == -1
print("rolling z-score > 3 flags:", df.index[df.roll_z.abs() > 3].strftime("%d %H:00").tolist(), "<- misses it: the fault inflates the rolling std")
print("physics residual > 6°C  :", df.index[df.residual > 6].strftime("%d %H:00").tolist(), "<- domain knowledge wins")
print("Isolation Forest flags   :", df.index[df.iforest].strftime("%d %H:00").tolist()[:8])
print("true fault period        :", t[200].strftime("%d %H:00"), "to", t[205].strftime("%d %H:00"))
