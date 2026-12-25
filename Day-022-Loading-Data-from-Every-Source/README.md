# Day 022 · Loading Data from Every Source

_Data Preprocessing_

## Data sources in real ML projects
| Source | How to load it |
|--------|----------------|
| CSV / TSV | `pd.read_csv(path, sep, usecols, dtype, parse_dates, nrows)` |
| Excel | `pd.read_excel(path, sheet_name=)` (needs openpyxl) |
| JSON / APIs | `pd.read_json`, `pd.json_normalize(nested)` |
| SQL databases | `pd.read_sql(query, connection)` |
| Parquet / Feather | `pd.read_parquet` (fast, columnar, keeps the types) |
| Big files | `chunksize=` to stream in parts, or Polars / Dask |
| Built-in datasets | `sklearn.datasets.load_*`, `fetch_openml` |
| Images / audio / text | folders of files plus a labels CSV |

## Good habits
- Never edit raw data by hand. Keep `data/raw` read-only and write processed files to `data/processed`.
- Choose the right `dtype`s (`category`, `float32`) to save memory.
- Check the shape, the types and missing values **right after loading**.

## Examples

### Example 1: CSV options: usecols, dtypes and chunks  ([`example_1.py`](example_1.py))

```python
import io
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
big = pd.DataFrame({"meter_id": rng.integers(1, 50, 10_000), "city": rng.choice(["KKR", "DEL", "AMB"], 10_000),
                    "kwh": rng.gamma(2, 3, 10_000).round(2), "notes": "x" * 20})
buf = io.StringIO(); big.to_csv(buf, index=False); buf.seek(0)
df = pd.read_csv(buf, usecols=["meter_id", "city", "kwh"], dtype={"city": "category", "kwh": "float32"})
print(df.dtypes.to_dict(), "| memory:", round(df.memory_usage(deep=True).sum() / 1024), "KB")
buf.seek(0)
total = sum(chunk["kwh"].sum() for chunk in pd.read_csv(buf, chunksize=2500))
print("total kWh computed chunk by chunk:", round(total, 1))
```

### Example 2: Nested JSON from an API and SQL  ([`example_2.py`](example_2.py))

```python
import json
import sqlite3
import pandas as pd

api_response = json.loads("""[
 {"id": 1, "name": "Asha", "address": {"city": "Delhi", "pin": "110001"}, "orders": [{"amt": 500}, {"amt": 200}]},
 {"id": 2, "name": "Ravi", "address": {"city": "Kurukshetra", "pin": "136119"}, "orders": [{"amt": 999}]}
]""")
users = pd.json_normalize(api_response, sep="_")
orders = pd.json_normalize(api_response, record_path="orders", meta=["id", "name"])
print(users.drop(columns="orders"), orders, sep="\n\n")

con = sqlite3.connect(":memory:")
orders.to_sql("orders", con, index=False)
print("\nfrom SQL:\n", pd.read_sql("SELECT name, SUM(amt) AS total FROM orders GROUP BY name", con))
```

### Example 3: Parquet vs CSV (if pyarrow is installed)  ([`example_3.py`](example_3.py))

```python
import os
import time
import numpy as np
import pandas as pd

df = pd.DataFrame(np.random.default_rng(0).normal(size=(200_000, 10)), columns=[f"f{i}" for i in range(10)])
t = time.perf_counter(); df.to_csv("d.csv", index=False); pd.read_csv("d.csv"); csv_t = time.perf_counter() - t
print(f"CSV: {os.path.getsize('d.csv') / 1e6:.1f} MB, write+read {csv_t:.2f}s")
try:
    t = time.perf_counter(); df.to_parquet("d.parquet"); pd.read_parquet("d.parquet"); pq_t = time.perf_counter() - t
    print(f"Parquet: {os.path.getsize('d.parquet') / 1e6:.1f} MB, write+read {pq_t:.2f}s")
    os.remove("d.parquet")
except ImportError:
    print("Parquet needs: pip install pyarrow")
os.remove("d.csv")
```

## Practice

1. Load only the first 1000 rows of a large CSV with `nrows`.
2. Flatten a JSON API response with 2 levels of nesting.
3. Load a table from SQLite, filter it in SQL, and compare that with filtering in Pandas.

---

[⬅ Day 021](../Day-021-Information-Theory-and-Maximum-Likelihood/README.md) · [🏠 Home](../README.md) · [Day 023 ➡](../Day-023-Exploratory-Data-Analysis-EDA-Workflow/README.md)
