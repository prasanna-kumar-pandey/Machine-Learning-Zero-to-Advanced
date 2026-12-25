# Day 027 · Feature Scaling: Standardization and Normalization — The scalers compared on data with an outlier
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler

x = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [100.0]])
out = {"raw": x.ravel()}
for s in [StandardScaler(), MinMaxScaler(), RobustScaler(), MaxAbsScaler()]:
    out[type(s).__name__] = s.fit_transform(x).ravel().round(3)
print(pd.DataFrame(out))
print("MinMax squashes the normal points close to 0 because of the outlier; RobustScaler keeps them spread out.")
