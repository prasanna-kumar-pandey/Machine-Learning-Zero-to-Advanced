# Day 022 · Loading Data from Every Source — Parquet vs CSV (if pyarrow is installed)
# Run: python example_3.py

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
