# Day 025 · Outlier Detection and Treatment — Z-score vs IQR vs MAD
# Run: python example_1.py

import numpy as np

rng = np.random.default_rng(0)
x = np.concatenate([rng.normal(50, 5, 200), [95, 110, 5, -20]])
z = (x - x.mean()) / x.std()
q1, q3 = np.percentile(x, [25, 75]); iqr = q3 - q1
mad = np.median(np.abs(x - np.median(x)))
mz = 0.6745 * (x - np.median(x)) / mad
print("Z-score |z|>3 :", np.sort(x[np.abs(z) > 3]).round(1))
print("IQR fences    :", np.sort(x[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)]).round(1))
print("Modified Z>3.5:", np.sort(x[np.abs(mz) > 3.5]).round(1))
print("the mean is pulled by the outliers:", x.mean().round(2), "| median:", np.median(x).round(2))
