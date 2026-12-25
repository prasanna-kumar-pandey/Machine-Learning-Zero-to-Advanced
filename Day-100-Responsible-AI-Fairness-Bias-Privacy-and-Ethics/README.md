# Day 100 · Responsible AI: Fairness, Bias, Privacy and Ethics

_MLOps and Career_

## Models can harm people
A model trained on biased history repeats that bias: loan approvals, hiring, policing, healthcare.

## Where bias comes from
Historical bias in the data, sampling bias (who's in the dataset), measurement bias, label bias, **proxy features** (a PIN code standing in for caste or religion), and feedback loops.

## Fairness metrics (compare them across groups)
| Metric | Requirement |
|--------|-------------|
| **Demographic parity** | equal positive rates across groups |
| **Equal opportunity** | equal true positive rates (recall) |
| Equalized odds | equal TPR **and** FPR |
| Calibration within groups | a score of 0.7 means 70% for every group |
| Disparate impact ratio | ≥ 0.8 (the "80% rule") |

These criteria can't all be satisfied at once, so choosing one is an **ethical decision**, not just a technical one.

## Mitigation
Pre-processing (reweighting, better data), in-processing (fairness constraints), post-processing (a separate threshold per group).

## More principles
Privacy (anonymisation, differential privacy, federated learning, India's DPDP Act), transparency (model cards, datasheets), human oversight, safety, and environmental cost.

Tools: Fairlearn, AIF360.

## Examples

### Example 1: Measuring fairness across groups  ([`example_1.py`](example_1.py))

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 6000
group = rng.choice(["A", "B"], n, p=[0.7, 0.3])
income = np.where(group == "A", rng.normal(60, 15, n), rng.normal(48, 15, n))   # historical inequality
credit = rng.normal(650, 60, n)
repaid = (0.03 * income + 0.01 * credit + rng.normal(0, 1, n) > 8.3).astype(int)
X = np.column_stack([income, credit])
pred = LogisticRegression(max_iter=1000).fit(X, repaid).predict(X)
df = pd.DataFrame({"group": group, "y": repaid, "pred": pred})
rows = []
for g, d in df.groupby("group"):
    rows.append({"group": g, "approval_rate": d.pred.mean(), "TPR (recall)": d.pred[d.y == 1].mean(), "FPR": d.pred[d.y == 0].mean()})
res = pd.DataFrame(rows).set_index("group").round(3)
print(res)
print("disparate impact ratio (B/A):", round(res.approval_rate["B"] / res.approval_rate["A"], 3), "(the 80% rule needs ≥ 0.8)")
print("equal opportunity gap:", round(abs(res["TPR (recall)"]["A"] - res["TPR (recall)"]["B"]), 3))
```

### Example 2: Mitigation: group-specific thresholds for equal opportunity  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 6000
group = rng.choice([0, 1], n, p=[0.7, 0.3])
income = np.where(group == 0, rng.normal(60, 15, n), rng.normal(48, 15, n))
credit = rng.normal(650, 60, n)
y = (0.03 * income + 0.01 * credit + rng.normal(0, 1, n) > 8.3).astype(int)
scores = LogisticRegression(max_iter=1000).fit(np.column_stack([income, credit]), y).predict_proba(np.column_stack([income, credit]))[:, 1]
tpr = lambda g, t: (scores[(group == g) & (y == 1)] >= t).mean()
target = tpr(0, 0.5)
thresholds = {0: 0.5, 1: min(np.linspace(0.05, 0.95, 181), key=lambda t: abs(tpr(1, t) - target))}
for g in [0, 1]:
    print(f"group {g}: threshold={thresholds[g]:.2f} TPR={tpr(g, thresholds[g]):.3f} approval={(scores[group == g] >= thresholds[g]).mean():.3f}")
print("Equal opportunity now holds, but it's a policy choice that should be discussed with stakeholders.")
```

### Example 3: A model card template  ([`example_3.py`](example_3.py))

```python
from datetime import date

card = {
    "Model": "Loan repayment classifier v1.2",
    "Date": str(date(2026, 11, 24)),
    "Intended use": "Assist (not replace) loan officers in prioritising applications",
    "Out-of-scope": "Fully automated rejection; use outside India",
    "Training data": "2019-2025 applications (n=48,000); group B under-represented (30%)",
    "Metrics": "AUC 0.86 overall | AUC 0.84 for group A, 0.81 for group B",
    "Fairness": "Disparate impact 0.83; equal-opportunity gap 0.04 after threshold adjustment",
    "Limitations": "Performance unknown for applicants without a credit history",
    "Ethical considerations": "Income reflects historical inequality; human review is required for rejections",
    "Contact": "ml-team@example.com",
}
print("# MODEL CARD\n" + "\n".join(f"**{k}:** {v}" for k, v in card.items()))
```

## Practice

1. Use Fairlearn's `MetricFrame` to compute these metrics automatically.
2. Find a proxy feature in a dataset that leaks a sensitive attribute.
3. Write a model card for one of your course projects.

---

[⬅ Day 099](../Day-099-ML-Project-Structure-Testing-ML-Code-and-Data-Validation/README.md) · [🏠 Home](../README.md) · [Day 101 ➡](../Day-101-How-to-Approach-Any-ML-Problem-The-Complete-Checklist/README.md)
