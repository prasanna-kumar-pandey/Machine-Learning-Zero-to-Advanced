# Day 028 · Feature Transformations: Log, Box-Cox, Binning and Polynomials

_Data Preprocessing_

## Fixing skewed distributions
Many models (linear models, anything that assumes normal data) work better when the features are roughly symmetric.
| Transform | Use it for |
|-----------|-----------|
| `log1p(x)` | right-skewed positive data (income, counts) |
| `sqrt(x)` | counts, moderate skew |
| **Box-Cox** | strictly positive data; finds the best power λ |
| **Yeo-Johnson** | works with zero and negative values too |
| **QuantileTransformer** | forces a uniform or normal shape (robust to outliers) |

## Binning (discretisation)
`pd.cut` (equal width), `pd.qcut` (equal frequency), `KBinsDiscretizer`. It's useful for non-linear effects (age groups) and for interpretability.

## Polynomial and interaction features
`PolynomialFeatures(degree=2)` adds x², x·y and so on. A linear model can then fit curves.

## Function transforms
`FunctionTransformer(np.log1p)` lets you use any function inside a pipeline. Also consider cyclic encoding: `sin` and `cos` of the hour or month.

## Examples

### Example 1: Log, Box-Cox, Yeo-Johnson and Quantile transforms  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Binning and cyclic encoding  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Polynomial features let a linear model fit curves  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

rng = np.random.default_rng(1)
X = rng.uniform(-3, 3, (200, 1))
y = 0.5 * X.ravel() ** 3 - X.ravel() ** 2 + 2 + rng.normal(0, 1, 200)
for d in [1, 2, 3, 6]:
    m = make_pipeline(PolynomialFeatures(degree=d), LinearRegression()).fit(X, y)
    print(f"degree {d}: R² = {m.score(X, y):.4f}")
pf = PolynomialFeatures(degree=2, include_bias=False).fit(np.zeros((1, 2)))
print("features made from [a, b]:", pf.get_feature_names_out(["a", "b"]))
```

## Practice

1. Box-Cox transform the diabetes target and compare a linear model's errors.
2. Encode the month (1–12) cyclically and plot the result on a circle.
3. Count how many features PolynomialFeatures(degree=3) makes from 10 inputs.

---

[⬅ Day 027](../Day-027-Feature-Scaling-Standardization-and-Normalization/README.md) · [🏠 Home](../README.md) · [Day 029 ➡](../Day-029-Feature-Engineering/README.md)
