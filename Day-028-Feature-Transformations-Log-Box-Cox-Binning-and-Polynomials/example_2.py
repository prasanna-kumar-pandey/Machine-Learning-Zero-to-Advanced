# Day 028 · Feature Transformations: Log, Box-Cox, Binning and Polynomials — Binning and cyclic encoding
# Run: python example_2.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

ages = pd.Series([3, 15, 22, 35, 47, 58, 66, 81])
print(pd.DataFrame({"age": ages,
                    "cut": pd.cut(ages, bins=[0, 12, 19, 35, 60, 120], labels=["child", "teen", "young", "middle", "senior"]),
                    "qcut": pd.qcut(ages, 4, labels=["Q1", "Q2", "Q3", "Q4"])}))
kb = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="kmeans", quantile_method="averaged_inverted_cdf")
print("k-means bins:", kb.fit_transform(ages.to_frame()).ravel())
hours = np.array([0, 6, 12, 18, 23])
print(pd.DataFrame({"hour": hours, "sin": np.sin(2 * np.pi * hours / 24).round(3), "cos": np.cos(2 * np.pi * hours / 24).round(3)}))
print("With sin/cos, hour 23 sits right next to hour 0. As a plain number they'd be 23 apart.")
