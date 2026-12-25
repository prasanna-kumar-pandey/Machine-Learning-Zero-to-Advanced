# Day 028 · Feature Transformations: Log, Box-Cox, Binning and Polynomials — Log, Box-Cox, Yeo-Johnson and Quantile transforms
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

rng = np.random.default_rng(0)
x = rng.lognormal(3, 1, (2000, 1))
results = {"raw": x, "log1p": np.log1p(x),
           "box-cox": PowerTransformer(method="box-cox").fit_transform(x),
           "yeo-johnson": PowerTransformer().fit_transform(x),
           "quantile->normal": QuantileTransformer(output_distribution="normal", random_state=0).fit_transform(x)}
print(pd.DataFrame({k: [pd.Series(v.ravel()).skew().round(3)] for k, v in results.items()}, index=["skew"]))
pt = PowerTransformer(method="box-cox").fit(x)
print("best Box-Cox lambda:", pt.lambdas_.round(3), "(close to 0 means a log transform)")
