# Day 024 · Handling Missing Values — SimpleImputer strategies and missing indicators
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

df = pd.DataFrame({"age": [25, np.nan, 35, 41, np.nan, 29],
                   "income": [30, 45, np.nan, 120, 52, np.nan],
                   "city": ["KKR", "DEL", np.nan, "DEL", "DEL", "AMB"]})
print("missing per column:\n", df.isna().sum().to_string())
num = SimpleImputer(strategy="median", add_indicator=True)
out = num.fit_transform(df[["age", "income"]])
print(pd.DataFrame(out, columns=["age", "income", "age_was_missing", "income_was_missing"]))
cat = SimpleImputer(strategy="most_frequent")
print("city:", cat.fit_transform(df[["city"]]).ravel())
