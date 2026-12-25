# Day 098 · Monitoring Models in Production: Data Drift and Concept Drift

_MLOps and Career_

## Models decay
The world changes: new customers, new fraud tactics, a new tariff, a sensor recalibrated, a pandemic.
| Type | What changes | Example |
|------|--------------|---------|
| **Data drift (covariate shift)** | P(X), the input distribution | a heatwave pushes temperatures beyond the training range |
| **Concept drift** | P(y \| X), the relationship itself | new spam tactics; behaviour after COVID |
| Label drift | P(y) | the fraud rate doubles |
| Data quality issues | broken pipelines | a column becomes all NaN; units change from kW to W |

## What to monitor
- **Inputs**: missing rates, ranges, and distribution tests (**PSI**, the KS test, Jensen-Shannon distance).
- **Outputs**: the distribution of predictions and of confidence scores.
- **Performance**: once the true labels arrive (often delayed).
- **System**: latency, errors, throughput.

## PSI (Population Stability Index)
Below 0.1: stable. 0.1–0.25: moderate drift. Above 0.25: significant drift, so investigate or retrain.

Tools: Evidently AI, WhyLabs, NannyML, Prometheus + Grafana.

## Examples

### Example 1: PSI and the KS test for drift detection  ([`example_1.py`](example_1.py))

```python
import numpy as np
from scipy import stats

def psi(expected, actual, bins=10):
    edges = np.percentile(expected, np.linspace(0, 100, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return np.sum((a - e) * np.log(a / e))

rng = np.random.default_rng(0)
train_temp = rng.normal(30, 5, 5000)
for name, live in [("same month next year", rng.normal(30, 5, 2000)), ("slightly warmer", rng.normal(32, 5, 2000)),
                   ("heatwave", rng.normal(38, 6, 2000))]:
    p = psi(train_temp, live); ks = stats.ks_2samp(train_temp, live)
    level = "stable" if p < 0.1 else "moderate" if p < 0.25 else "SIGNIFICANT -> retrain"
    print(f"{name:<21} PSI={p:.3f} ({level:<22}) KS p-value={ks.pvalue:.4f}")
```

### Example 2: Monitoring model performance over time with delayed labels  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(1)
def month_data(m, n=800):
    X = rng.normal(size=(n, 3)); X[:, 0] += 0.15 * max(0, m - 6)           # drift begins in month 7
    w = np.array([1.5, -1.0, 0.5]) if m < 9 else np.array([0.2, -1.0, 1.8])   # concept drift in month 9
    return X, (X @ w + rng.normal(0, 0.5, n) > 0).astype(int)

X0, y0 = month_data(0)
model = LogisticRegression().fit(X0, y0)
rows = []
for m in range(1, 13):
    X, y = month_data(m)
    rows.append({"month": m, "feature0_mean": X[:, 0].mean().round(2), "positive_rate_predicted": model.predict(X).mean().round(2),
                 "accuracy": round(model.score(X, y), 3)})
df = pd.DataFrame(rows)
df["alert"] = np.where(df.accuracy < 0.85, "🚨 retrain", "")
print(df.to_string(index=False))
```

### Example 3: A data-quality monitor for incoming batches  ([`example_3.py`](example_3.py))

```python
import numpy as np
import pandas as pd

EXPECTED = {"temp_c": (-10, 55), "load_kw": (0, 5000), "voltage_v": (200, 260)}
def check_batch(df, reference):
    issues = []
    for col, (lo, hi) in EXPECTED.items():
        if col not in df:
            issues.append(f"missing column {col}"); continue
        miss = df[col].isna().mean()
        if miss > 0.05: issues.append(f"{col}: {miss:.0%} missing")
        out = ((df[col] < lo) | (df[col] > hi)).mean()
        if out > 0.01: issues.append(f"{col}: {out:.0%} out of range [{lo}, {hi}]")
        shift = abs(df[col].mean() - reference[col].mean()) / reference[col].std()
        if shift > 1: issues.append(f"{col}: mean shifted by {shift:.1f} standard deviations")
    return issues or ["✅ batch OK"]

rng = np.random.default_rng(0)
ref = pd.DataFrame({"temp_c": rng.normal(30, 5, 1000), "load_kw": rng.normal(1200, 300, 1000), "voltage_v": rng.normal(230, 4, 1000)})
good = ref.sample(200, random_state=1)
bad = good.copy(); bad["load_kw"] = bad["load_kw"] * 1000; bad.loc[bad.index[:30], "temp_c"] = np.nan   # units bug + missing values
print("good batch:", check_batch(good, ref))
print("bad batch :", check_batch(bad, ref))
```

## Practice

1. Compute the PSI of every feature between a training set and a "future" set you simulate.
2. Install Evidently and generate a data-drift HTML report.
3. Design a retraining policy: what triggers retraining, and how do you validate the new model?

---

[⬅ Day 097](../Day-097-Experiment-Tracking-and-Reproducibility/README.md) · [🏠 Home](../README.md) · [Day 099 ➡](../Day-099-ML-Project-Structure-Testing-ML-Code-and-Data-Validation/README.md)
