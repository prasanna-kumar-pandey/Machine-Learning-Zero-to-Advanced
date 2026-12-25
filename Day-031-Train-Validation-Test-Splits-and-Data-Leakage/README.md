# Day 031 · Train/Validation/Test Splits and Data Leakage

_Data Preprocessing_

## Why split?
A model must be judged on data it has **never seen**.
- **Train** (~60–80%): learn the parameters.
- **Validation** (~10–20%): tune the hyperparameters and choose a model.
- **Test** (~10–20%): the final, **one-time**, unbiased estimate. Never tune on it!

## Splitting strategies
| Situation | Split |
|-----------|-------|
| Classification | `stratify=y`, so the class ratios are kept |
| Time series | split **by time** (train on the past, test on the future) and never shuffle |
| Grouped data (patients, users) | `GroupShuffleSplit`, so one person's data never appears in both |
| Small data | cross-validation instead of a single split |

## Data leakage: the #1 silent killer of ML projects
Information from outside the training data sneaks into the model, so test scores look great and production performance is terrible.
- **Preprocessing leakage**: scaling, imputing or selecting features on all the data before splitting. Fix: use pipelines.
- **Target leakage**: a feature that is caused by the target (`refund_issued` when predicting fraud).
- **Temporal leakage**: using future data to predict the past.
- **Duplicate leakage**: the same sample appears in both train and test.
- **Group leakage**: the same patient appears in both sets.

## Examples

### Example 1: Stratified train/val/test split  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000, weights=[0.9, 0.1], random_state=0)
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
for name, part in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(f"{name:<5} n={len(part):<4} positive rate={part.mean():.3f}")
_, _, _, y_bad = train_test_split(X, y, test_size=0.05, random_state=3)
print("without stratify, a small test set can get a skewed class ratio:", y_bad.mean().round(3))
```

### Example 2: Target leakage: a feature that's too good to be true  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 3000
df = pd.DataFrame({"amount": rng.gamma(2, 2000, n), "hour": rng.integers(0, 24, n), "foreign": rng.integers(0, 2, n)})
fraud = (rng.random(n) < 0.02 + 0.08 * df.foreign + 0.0000035 * df.amount).astype(int)
df["chargeback_filed"] = fraud & (rng.random(n) < 0.95)    # this only happens AFTER fraud is discovered!
X_tr, X_te, y_tr, y_te = train_test_split(df, fraud, stratify=fraud, random_state=0)
for cols in [list(df.columns), ["amount", "hour", "foreign"]]:
    m = RandomForestClassifier(random_state=0).fit(X_tr[cols], y_tr)
    print(f"features {cols}: test accuracy on fraud cases = {m.score(X_te[cols][y_te == 1], y_te[y_te == 1]):.2f}")
print("The first model looks perfect but is useless: chargebacks aren't known at prediction time.")
```

### Example 3: Time-based and group-based splits  ([`example_3.py`](example_3.py))

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit

ts = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=12, freq="MS"), "load": np.arange(12) * 10 + 300})
cut = ts.date < "2026-10-01"
print("time split -> train up to", ts.date[cut].max().date(), "| test from", ts.date[~cut].min().date())
for i, (tr, te) in enumerate(TimeSeriesSplit(n_splits=3).split(ts)):
    print(f"  TimeSeriesSplit fold {i}: train months {tr.min()}-{tr.max()}, test {te.min()}-{te.max()}")
patients = np.repeat(["P1", "P2", "P3", "P4", "P5"], 4)
gss = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=0)
tr, te = next(gss.split(np.zeros(len(patients)), groups=patients))
print("group split: train patients", set(patients[tr]), "| test patients", set(patients[te]), "-> no overlap")
```

## Practice

1. Find a leaky feature in a Kaggle dataset you know, and explain why it leaks.
2. Show that shuffling a time series before splitting inflates the test score.
3. Remove exact duplicate rows that appear in both train and test, then re-evaluate.

---

[⬅ Day 030](../Day-030-Feature-Selection/README.md) · [🏠 Home](../README.md) · [Day 032 ➡](../Day-032-Scikit-learn-API-Pipelines-and-ColumnTransformer/README.md)
