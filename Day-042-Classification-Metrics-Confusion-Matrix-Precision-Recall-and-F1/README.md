# Day 042 · Classification Metrics: Confusion Matrix, Precision, Recall and F1

_Classification_

## The confusion matrix
| | Predicted − | Predicted + |
|--|--|--|
| **Actual −** | TN | **FP** (Type I error) |
| **Actual +** | **FN** (Type II error) | TP |

## Metrics
| Metric | Formula | It answers |
|--------|---------|-----------|
| Accuracy | (TP + TN)/all | how many are right overall? ⚠️ misleading for imbalanced data |
| **Precision** | TP/(TP + FP) | when I say positive, how often am I right? |
| **Recall (sensitivity)** | TP/(TP + FN) | of all the real positives, how many did I catch? |
| Specificity | TN/(TN + FP) | of the real negatives, how many did I clear? |
| **F1** | 2PR/(P + R) | a balance of precision and recall |
| Fβ | weights recall β times more | |
| Balanced accuracy | mean recall across classes | for imbalanced data |
| MCC | correlation-like, −1 to 1 | the best single number for imbalanced data |

## Which one matters?
- **Cancer screening, fraud, faults**: missing a positive is costly → **recall**.
- **Spam filter, a court verdict**: a false alarm is costly → **precision**.
- Multiclass averages: **macro** (each class equal), **weighted** (by class size), **micro** (overall).

## Examples

### Example 1: Building the confusion matrix and metrics by hand  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0])
y_pred = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
TP = ((y_pred == 1) & (y_true == 1)).sum(); FP = ((y_pred == 1) & (y_true == 0)).sum()
FN = ((y_pred == 0) & (y_true == 1)).sum(); TN = ((y_pred == 0) & (y_true == 0)).sum()
P, R = TP / (TP + FP), TP / (TP + FN)
print(f"TP={TP} FP={FP} FN={FN} TN={TN}")
print(f"precision={P:.3f} recall={R:.3f} F1={2 * P * R / (P + R):.3f} accuracy={(TP + TN) / len(y_true):.3f}")
print("sklearn:", *(round(float(f(y_true, y_pred)), 3) for f in [precision_score, recall_score, f1_score, accuracy_score]))
print(confusion_matrix(y_true, y_pred))
```

### Example 2: The accuracy trap on imbalanced data  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score, balanced_accuracy_score, matthews_corrcoef
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=5000, weights=[0.98, 0.02], class_sep=1.5, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
for name, m in [("always 'no fault'", DummyClassifier(strategy="most_frequent")),
                ("logistic regression", LogisticRegression(class_weight="balanced"))]:
    p = m.fit(X_tr, y_tr).predict(X_te)
    print(f"{name:<21} acc={accuracy_score(y_te, p):.3f} recall={recall_score(y_te, p):.3f} "
          f"F1={f1_score(y_te, p):.3f} bal_acc={balanced_accuracy_score(y_te, p):.3f} MCC={matthews_corrcoef(y_te, p):.3f}")
print("Very high accuracy while catching ZERO faults!")
```

### Example 3: A multiclass classification report and confusion matrix plot  ([`example_3.py`](example_3.py))

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
pred = GaussianNB().fit(X_tr, y_tr).predict(X_te)
print(classification_report(y_te, pred, digits=3))
ConfusionMatrixDisplay.from_predictions(y_te, pred, cmap="Blues")
plt.title("Which digits get confused with which?")
plt.show()
```

## Practice

1. Which metric would you use for transformer fault detection? Explain why.
2. Compute macro and weighted F1 by hand for a 3-class example.
3. Write a function that prints a nicely formatted confusion matrix with labels.

---

[⬅ Day 041](../Day-041-Multiclass-Classification-One-vs-Rest-and-Softmax/README.md) · [🏠 Home](../README.md) · [Day 043 ➡](../Day-043-ROC-AUC-Precision-Recall-Curves-Thresholds-and-Calibration/README.md)
