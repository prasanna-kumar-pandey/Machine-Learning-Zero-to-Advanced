# Day 101 · How to Approach Any ML Problem: The Complete Checklist

_MLOps and Career_

## 1. Frame the problem
- What decision will the model support? What does success look like **in business terms**?
- Is ML even needed (could a rule work)? What's the baseline?
- Which type of problem is it (regression, classification, ranking, clustering, forecasting)? Which metric, aligned with the real costs?

## 2. Data
- What data is available **at prediction time**? Think about leakage!
- How many samples? Are the labels good? Is the data imbalanced?
- Split first (stratified, by time, or by group). Lock the test set away.

## 3. EDA → 4. Clean → 5. Features
Missing values, outliers, encoding, scaling, domain features. Everything goes inside a pipeline.

## 6. Model
Start simple (a dummy baseline, then linear models), then trees and boosting, then deep learning if the data is unstructured (images, text, audio) or very large.

## 7. Evaluate
CV, the right metrics, learning curves, error analysis (look at the mistakes!), calibration, fairness.

## 8. Tune and ensemble
Random or Bayesian search, early stopping, stacking if it's worth it.

## 9. Deploy and monitor
Save the pipeline, an API or batch job, logging, drift monitoring, a retraining plan.

## 10. Communicate
Explain the results with plots, SHAP and plain language. State the limitations honestly.

## Examples

### Example 1: The full workflow in one script, start to finish  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd

rng = np.random.default_rng(0)
n = 3000
df = pd.DataFrame({"tenure": rng.integers(1, 72, n), "monthly": rng.normal(700, 200, n).round(0),
                   "contract": rng.choice(["monthly", "yearly", "2-year"], n, p=[0.55, 0.3, 0.15]),
                   "complaints": rng.poisson(0.6, n), "autopay": rng.choice(["yes", "no"], n)})
df.loc[rng.random(n) < 0.05, "monthly"] = np.nan
logit = -1.2 - 0.04 * df.tenure + 0.002 * df.monthly.fillna(700) + 0.7 * df.complaints + (df.contract == "monthly") * 1.2 - (df.autopay == "yes") * 0.5
df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

X, y = df.drop(columns="churn"), df.churn                                    # 1. frame: churn (binary), metric: ROC-AUC + recall
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.2, random_state=0)   # 2. split FIRST
print(f"churn rate {y.mean():.1%} | train {len(X_tr)} | test {len(X_te)}")
pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["tenure", "monthly", "complaints"]),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), ["contract", "autopay"])])          # 3-5. preprocessing pipeline
cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = {"baseline": DummyClassifier(strategy="prior"), "logistic": LogisticRegression(class_weight="balanced"),
          "boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=0)}
for name, m in models.items():                                                                   # 6-7. compare with CV
    print(f"{name:<9} CV ROC-AUC = {cross_val_score(make_pipeline(pre, m), X_tr, y_tr, cv=cv, scoring='roc_auc').mean():.3f}")
best = make_pipeline(pre, models["logistic"]).fit(X_tr, y_tr)
p = best.predict_proba(X_te)[:, 1]                                                                # 8. final, one-time test
print(f"\nTEST ROC-AUC = {roc_auc_score(y_te, p):.3f}")
print(classification_report(y_te, p >= 0.5, digits=3))
```

### Example 2: Error analysis: look at where the model fails  ([`example_2.py`](example_2.py))

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

digits = load_digits()
pred = cross_val_predict(LogisticRegression(max_iter=3000), digits.data, digits.target, cv=5)
proba = cross_val_predict(LogisticRegression(max_iter=3000), digits.data, digits.target, cv=5, method="predict_proba")
errors = pd.DataFrame({"true": digits.target, "pred": pred, "confidence": proba.max(1)})[pred != digits.target]
print(f"{len(errors)} errors out of {len(pred)}")
print("most common confusions:\n", errors.groupby(["true", "pred"]).size().sort_values(ascending=False).head(5).to_string())
worst = errors.sort_values("confidence", ascending=False).iloc[0]
print(f"\nmost confident mistake: a true {worst.true} predicted as {worst.pred} with {worst.confidence:.0%} confidence")
img = digits.images[worst.name]
print("\n".join("".join(" .:-=+*#%@"[int(v / 16 * 9)] for v in row) for row in img), "\n-> label noise? A genuinely ambiguous digit? Check it!")
```

### Example 3: A quick model-comparison harness for any tabular dataset  ([`example_3.py`](example_3.py))

```python
import time
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_wine(return_X_y=True)
candidates = {"LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
              "SVM": make_pipeline(StandardScaler(), SVC()),
              "RandomForest": RandomForestClassifier(random_state=0),
              "HistGB": HistGradientBoostingClassifier(random_state=0)}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print(f"{'model':<13}{'accuracy':>10}{'± std':>8}{'f1_macro':>10}{'fit s':>7}")
for name, m in candidates.items():
    r = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "f1_macro"])
    print(f"{name:<13}{r['test_accuracy'].mean():>10.4f}{r['test_accuracy'].std():>8.4f}{r['test_f1_macro'].mean():>10.4f}{r['fit_time'].mean():>7.3f}")
```

## Practice

1. Apply the 10-step checklist to a Kaggle competition and write a one-page report.
2. Do an error analysis on any regression model: where are the residuals largest?
3. Turn the comparison harness into a reusable function `compare_models(X, y)`.

---

[⬅ Day 100](../Day-100-Responsible-AI-Fairness-Bias-Privacy-and-Ethics/README.md) · [🏠 Home](../README.md) · [Day 102 ➡](../Day-102-Machine-Learning-Interview-Questions-with-Answers/README.md)
