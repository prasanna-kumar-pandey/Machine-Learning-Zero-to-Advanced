# Day 026 · Encoding Categorical Variables

_Data Preprocessing_

## Models need numbers
| Encoding | How it works | Best for |
|----------|--------------|----------|
| **Label encoding** | category → 0, 1, 2… | **targets**, or tree models |
| **Ordinal encoding** | follows a meaningful order (low < med < high) | ordered categories |
| **One-hot encoding** | one 0/1 column per category | nominal features, linear models (few categories) |
| Dummy (drop first) | one-hot minus one column | avoids the "dummy trap" in linear regression |
| **Frequency / count** | category → how often it appears | high-cardinality features |
| **Target (mean) encoding** | category → the mean target value (with smoothing and CV!) | high-cardinality features, boosting |
| Binary / hashing | categories → a few bits | very high cardinality (millions) |
| Embeddings | learned vectors | deep learning |

## Pitfalls
- Label-encoding a *nominal* feature for a linear model invents an order that doesn't exist (Delhi < Mumbai?).
- Categories that appear only in the test set → use `OneHotEncoder(handle_unknown="ignore")`.
- Target encoding **leaks** the label unless you fit it out-of-fold.

## Examples

### Example 1: Label, ordinal and one-hot encoding  ([`example_1.py`](example_1.py))

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, OneHotEncoder

df = pd.DataFrame({"city": ["Delhi", "Pune", "Delhi", "Kurukshetra"],
                   "size": ["small", "large", "medium", "small"],
                   "label": ["yes", "no", "yes", "no"]})
print("label encoder (target):", LabelEncoder().fit_transform(df["label"]))
ordinal = OrdinalEncoder(categories=[["small", "medium", "large"]])
print("ordinal size:", ordinal.fit_transform(df[["size"]]).ravel())
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
print(pd.DataFrame(ohe.fit_transform(df[["city"]]), columns=ohe.get_feature_names_out()))
print("unseen city 'Agra' ->", ohe.transform(pd.DataFrame({"city": ["Agra"]})))
print(pd.get_dummies(df, columns=["city"], drop_first=True, dtype=int))
```

### Example 2: Frequency encoding and target encoding (done the safe way)  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

rng = np.random.default_rng(0)
n = 2000
city = rng.choice([f"city_{i}" for i in range(60)], n)
risk = {c: rng.uniform(0.05, 0.6) for c in np.unique(city)}
y = (rng.random(n) < np.vectorize(risk.get)(city)).astype(int)
df = pd.DataFrame({"city": city, "churn": y})
df["city_freq"] = df["city"].map(df["city"].value_counts(normalize=True))
te = TargetEncoder(target_type="binary", random_state=0)                # cross-fitted internally
df["city_te"] = te.fit_transform(df[["city"]], df["churn"]).ravel()
print(df.head())
print("correlation with churn: freq =", df.city_freq.corr(df.churn).round(3), "| target-encoded =", df.city_te.corr(df.churn).round(3))
```

### Example 3: Why encoding matters: comparing them in a model  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
import pandas as pd

rng = np.random.default_rng(1)
colour = rng.choice(["red", "green", "blue", "yellow"], 3000)
y = np.isin(colour, ["blue", "yellow"]).astype(int) ^ (rng.random(3000) < 0.1)
X = pd.DataFrame({"colour": colour})
for name, enc in [("ordinal (fake order)", OrdinalEncoder()), ("one-hot", OneHotEncoder())]:
    pipe = make_pipeline(make_column_transformer((enc, ["colour"])), LogisticRegression())
    print(f"{name:<22} accuracy = {cross_val_score(pipe, X, y, cv=5).mean():.3f}")
print("Ordinal codes blue=0, green=1, red=2, yellow=3: {blue, yellow} vs {green, red} can't be split by one threshold")
```

## Practice

1. One-hot encode every categorical column of a DataFrame automatically using its dtypes.
2. Implement smoothed target encoding by hand with K-fold to avoid leakage.
3. What happens to the number of columns when you one-hot encode a feature with 10,000 categories?

---

[⬅ Day 025](../Day-025-Outlier-Detection-and-Treatment/README.md) · [🏠 Home](../README.md) · [Day 027 ➡](../Day-027-Feature-Scaling-Standardization-and-Normalization/README.md)
