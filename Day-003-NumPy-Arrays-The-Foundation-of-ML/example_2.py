# Day 003 · NumPy Arrays: The Foundation of ML — Speed: Python list vs NumPy
# Run: python example_2.py

import time
import numpy as np

n = 2_000_000
py_list = list(range(n))
arr = np.arange(n)

t = time.perf_counter(); squares = [x * x for x in py_list]; t_list = time.perf_counter() - t
t = time.perf_counter(); squares_np = arr * arr; t_np = time.perf_counter() - t
print(f"list: {t_list:.4f}s | numpy: {t_np:.4f}s | NumPy is {t_list / t_np:.0f}x faster")
print("memory per element: list ≈ 28+8 bytes, numpy int64 =", arr.itemsize, "bytes")
