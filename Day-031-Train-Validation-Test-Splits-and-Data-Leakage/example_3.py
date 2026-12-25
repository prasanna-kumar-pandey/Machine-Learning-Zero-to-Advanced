# Day 031 · Train/Validation/Test Splits and Data Leakage — Time-based and group-based splits
# Run: python example_3.py

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit

ts = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=12, freq="MS"), "load": np.arange(12) * 10 + 300})
cut = ts.date < "2026-10-01"
print("time split -> train up to", ts.date[cut].max().date(), "| test from", ts.date[~cut].min().date())
for i, (tr, te) in enumerate(TimeSeriesSplit(n_splits=3).split(ts)):
    print(f"  TimeSeriesSplit fold {i}: train months {tr.min()}-{tr.max()}, test {te.min()}-{te.max()}")
patients = np.repeat(["P1", "P2", "P3", "P4", "P5"], 4)
gss = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=0)
tr, te = next(gss.split(np.zeros(len(patients)), groups=patients))
print("group split: train patients", set(patients[tr]), "| test patients", set(patients[te]), "-> no overlap")
