# Day 010 · Pandas Data Cleaning: Missing Values, Types, Strings and Dates

_Foundations_

## A cleaning checklist
1. **Missing values**: `isna().sum()`, `dropna()`, `fillna()`, `interpolate()`
2. **Duplicates**: `duplicated()`, `drop_duplicates(subset=...)`
3. **Wrong types**: `astype`, `pd.to_numeric(errors="coerce")`, `pd.to_datetime`
4. **Messy strings**: `.str.strip()`, `.str.lower()`, `.str.replace()`, `.str.extract(regex)`
5. **Inconsistent categories**: `map` or `replace` ("M", "male", "Male" → "male")
6. **Dates**: `.dt.year`, `.dt.month`, `.dt.dayofweek`, `.dt.hour`, differences between dates
7. **Custom logic**: `apply`, `map`, `np.select`, `pd.cut` (binning)

## Performance tips
Use vectorised `.str` and `.dt` methods instead of `apply` with a lambda wherever you can. Use the `category` type for repeated strings to save memory.

## Examples

### Example 1: Cleaning a messy dataset  ([`example_1.py`](example_1.py))

```python
import pandas as pd
import numpy as np

raw = pd.DataFrame({
    "name": [" asha ", "RAVI", "Meera", "Meera", None],
    "gender": ["F", "male", "female", "female", "M"],
    "salary": ["52,000", "61000", "n/a", "n/a", "45000"],
    "joined": ["2024-01-15", "15/03/2023", "2022-07-01", "2022-07-01", "2021-11-30"],
})
df = raw.drop_duplicates().copy()
df["name"] = df["name"].str.strip().str.title().fillna("Unknown")
df["gender"] = df["gender"].str.lower().map({"f": "F", "female": "F", "m": "M", "male": "M"})
df["salary"] = pd.to_numeric(df["salary"].str.replace(",", ""), errors="coerce")
df["salary"] = df["salary"].fillna(df["salary"].median())
df["joined"] = pd.to_datetime(df["joined"], format="mixed", dayfirst=True)
print(df, df.dtypes, sep="\n")
```

### Example 2: Date features and binning  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Missing value strategies compared  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Clean a phone-number column by extracting exactly 10 digits with `.str.extract`.
2. Convert a `category` text column and compare the memory usage before and after.
3. Find the hour of day with the highest average load in a time series.

---

[⬅ Day 009](../Day-009-Pandas-GroupBy-Aggregation-Pivot-and-Merge/README.md) · [🏠 Home](../README.md) · [Day 011 ➡](../Day-011-Data-Visualization-with-Matplotlib/README.md)
