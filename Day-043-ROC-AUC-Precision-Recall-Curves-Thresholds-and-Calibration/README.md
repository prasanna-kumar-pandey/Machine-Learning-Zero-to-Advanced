# Day 043 · ROC-AUC, Precision-Recall Curves, Thresholds and Calibration

_Classification_

## Moving the threshold
A classifier outputs **scores or probabilities**. The 0.5 threshold is just the default.
- A **lower** threshold gives more positives: higher recall, lower precision.
- A **higher** threshold gives fewer positives: higher precision, lower recall.

## ROC curve
Plots TPR (recall) against FPR (1 − specificity) for **every** threshold.
**AUC** = the probability that a random positive gets a higher score than a random negative. 0.5 is random and 1.0 is perfect.

## Precision-Recall curve
**Better than ROC for imbalanced data.** Its summary is **Average Precision (AP)**, and the baseline is the positive rate.

## Choosing a threshold
Maximise F1, Youden's J (TPR − FPR), or **minimise the business cost** (for example, a missed fault costs ₹5 lakh and a false alarm costs ₹5,000).

## Calibration
Does "70% probability" really come true 70% of the time? Check with `calibration_curve`. Fix it with `CalibratedClassifierCV` (sigmoid or isotonic). The **Brier score** measures calibration.

## Examples

### Example 1: ROC and PR curves with AUC  ([`example_1.py`](example_1.py))

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=4000, weights=[0.9, 0.1], n_informative=6, random_state=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
for m in [LogisticRegression(max_iter=1000), RandomForestClassifier(random_state=0)]:
    m.fit(X_tr, y_tr); s = m.predict_proba(X_te)[:, 1]
    print(f"{type(m).__name__:<24} ROC-AUC={roc_auc_score(y_te, s):.3f}  AP={average_precision_score(y_te, s):.3f}")
    RocCurveDisplay.from_predictions(y_te, s, name=type(m).__name__, ax=a1)
    PrecisionRecallDisplay.from_predictions(y_te, s, name=type(m).__name__, ax=a2)
a1.plot([0, 1], [0, 1], "k--"); a2.axhline(y_te.mean(), ls="--", c="k", label="baseline")
fig.tight_layout(); plt.show()
```

### Example 2: Choosing the threshold by business cost  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=6000, weights=[0.95, 0.05], n_informative=5, random_state=3)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
scores = RandomForestClassifier(random_state=0).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
COST_FN, COST_FP = 500_000, 5_000           # ₹: a missed fault vs a false alarm
best = None
print(f"{'thr':>5} {'FN':>4} {'FP':>5} {'total cost ₹':>14}")
for t in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
    tn, fp, fn, tp = confusion_matrix(y_te, scores >= t).ravel()
    cost = fn * COST_FN + fp * COST_FP
    best = min(best or (cost, t), (cost, t))
    print(f"{t:>5} {fn:>4} {fp:>5} {cost:>14,}")
print(f"best threshold = {best[1]} (cost ₹{best[0]:,}). The default 0.5 is NOT optimal here!")
```

### Example 3: Calibration curves and fixing calibration  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC

X, y = make_classification(n_samples=10000, n_informative=4, n_redundant=6, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
for name, m in [("GaussianNB (overconfident)", GaussianNB()), ("NB + isotonic", CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=3)),
                ("LinearSVC + sigmoid", CalibratedClassifierCV(LinearSVC(), cv=3))]:
    p = m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_te, p, n_bins=5)
    print(f"{name:<27} Brier={brier_score_loss(y_te, p):.4f}  predicted={mean_pred.round(2)}  actual={frac_pos.round(2)}")
```

## Practice

1. Find the threshold that maximises F1 using `precision_recall_curve`.
2. Explain AUC = 0.5 and AUC = 0.3. What would you do with a model whose AUC is 0.3?
3. Plot the calibration curve for logistic regression vs a random forest.

---

[⬅ Day 042](../Day-042-Classification-Metrics-Confusion-Matrix-Precision-Recall-and-F1/README.md) · [🏠 Home](../README.md) · [Day 044 ➡](../Day-044-K-Nearest-Neighbors-KNN/README.md)
