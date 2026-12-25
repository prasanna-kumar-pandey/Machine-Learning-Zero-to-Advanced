# Day 099 · ML Project Structure, Testing ML Code and Data Validation

_MLOps and Career_

## A clean project layout
```
ml-project/
├── data/            raw/ (read-only), processed/
├── notebooks/       exploration only
├── src/
│   ├── data.py      loading and cleaning
│   ├── features.py  feature engineering
│   ├── train.py     the training entry point
│   ├── predict.py   inference
│   └── evaluate.py
├── models/          saved artifacts (not in git; use DVC)
├── tests/           pytest tests
├── configs/         YAML configs
├── requirements.txt
└── README.md
```
## What to test in ML code
| Test | Example |
|------|---------|
| Unit tests | feature functions give the expected output on tiny inputs |
| **Data validation** | schema, types, ranges, uniqueness, no target leakage |
| Shape and contract tests | the model accepts a DataFrame with the expected columns |
| **Invariance tests** | changing an irrelevant feature doesn't change the prediction |
| **Directional tests** | more study hours shouldn't lower the predicted marks |
| Minimum performance | accuracy ≥ a threshold on a fixed "golden" set |
| Overfit-one-batch | a neural net must be able to memorise a tiny batch (a sanity check) |

Tools: pytest, **Great Expectations** / **pandera** (data validation), pre-commit, CI (GitHub Actions).

## Examples

### Example 1: Data validation with a simple schema  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd

SCHEMA = {
    "customer_id": {"dtype": "int", "unique": True},
    "age": {"dtype": "int", "min": 18, "max": 100},
    "plan": {"dtype": "object", "allowed": {"basic", "pro", "max"}},
    "monthly_bill": {"dtype": "float", "min": 0, "nullable": False},
}
def validate(df):
    errors = []
    for col, rules in SCHEMA.items():
        if col not in df: errors.append(f"missing column: {col}"); continue
        s = df[col]
        if rules.get("unique") and s.duplicated().any(): errors.append(f"{col}: {s.duplicated().sum()} duplicates")
        if "min" in rules and (s < rules["min"]).any(): errors.append(f"{col}: values below {rules['min']}")
        if "max" in rules and (s > rules["max"]).any(): errors.append(f"{col}: values above {rules['max']}")
        if "allowed" in rules and not set(s.dropna()) <= rules["allowed"]: errors.append(f"{col}: unexpected {set(s.dropna()) - rules['allowed']}")
        if rules.get("nullable") is False and s.isna().any(): errors.append(f"{col}: {s.isna().sum()} nulls")
    return errors

good = pd.DataFrame({"customer_id": [1, 2, 3], "age": [25, 40, 61], "plan": ["basic", "pro", "max"], "monthly_bill": [199.0, 499.0, 999.0]})
bad = pd.DataFrame({"customer_id": [1, 1, 3], "age": [17, 40, 130], "plan": ["basic", "PRO", "max"], "monthly_bill": [199.0, np.nan, -5.0]})
print("good:", validate(good) or "✅ valid")
print("bad :", *validate(bad), sep="\n  ❌ ")
```

### Example 2: Behavioural tests for a model (invariance and directional)  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(0)
n = 2000
hours, attendance, roll_no = rng.uniform(0, 10, n), rng.uniform(50, 100, n), rng.integers(1, 500, n)
marks = 20 + 5 * hours + 0.3 * attendance + rng.normal(0, 5, n)
X = np.column_stack([hours, attendance, roll_no])
model = GradientBoostingRegressor(random_state=0).fit(X, marks)

def test_directional_study_hours():
    base = np.array([[4.0, 80, 100]])
    more = base.copy(); more[0, 0] = 8.0
    assert model.predict(more)[0] > model.predict(base)[0], "more study should not lower marks"

def test_invariance_roll_number():
    a, b = np.array([[5.0, 85, 10]]), np.array([[5.0, 85, 450]])
    assert abs(model.predict(a)[0] - model.predict(b)[0]) < 3, "the roll number should not matter much"

def test_minimum_performance():
    assert model.score(X, marks) > 0.8

for test in [test_directional_study_hours, test_invariance_roll_number, test_minimum_performance]:
    try:
        test(); print("PASS", test.__name__)
    except AssertionError as e:
        print("FAIL", test.__name__, "-", e)
print("Save these as tests/test_model.py and run: pytest -v")
```

### Example 3: A sanity check: can the network overfit one batch?  ([`example_3.py`](example_3.py))

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
X, y = torch.randn(16, 20), torch.randint(0, 4, (16,))
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 4))
opt = torch.optim.Adam(model.parameters(), 1e-2)
for step in range(200):
    opt.zero_grad(); loss = nn.functional.cross_entropy(model(X), y); loss.backward(); opt.step()
acc = (model(X).argmax(1) == y).float().mean().item()
print(f"after 200 steps on one batch: loss={loss.item():.4f}, accuracy={acc:.2f}")
print("✅ the pipeline can learn" if acc == 1.0 else "❌ bug: the model can't even memorise 16 samples (check labels, loss, lr...)")
```

## Practice

1. Write pytest tests for 3 feature-engineering functions from your projects.
2. Validate a DataFrame with `pandera` (`pip install pandera`).
3. Set up a GitHub Actions workflow that runs `pytest` on every push.

---

[⬅ Day 098](../Day-098-Monitoring-Models-in-Production-Data-Drift-and-Concept-Drift/README.md) · [🏠 Home](../README.md) · [Day 100 ➡](../Day-100-Responsible-AI-Fairness-Bias-Privacy-and-Ethics/README.md)
