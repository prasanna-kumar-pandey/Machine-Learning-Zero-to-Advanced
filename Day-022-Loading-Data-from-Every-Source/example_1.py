# Day 022 · Loading Data from Every Source — CSV options: usecols, dtypes and chunks
# Run: python example_1.py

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
