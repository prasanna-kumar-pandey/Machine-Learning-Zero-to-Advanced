# Day 050 · Handling Imbalanced Data — Resampling correctly inside cross-validation
# Run: python example_3.py

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold

class RandomOversampleClassifier(BaseEstimator, ClassifierMixin):
    """Oversamples the minority class ONLY on the data passed to fit (the training folds)."""
    def __init__(self, estimator=None, seed=0):
        self.estimator, self.seed = estimator, seed
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        minority = np.flatnonzero(y == 1)
        extra = rng.choice(minority, size=(y == 0).sum() - len(minority), replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        self.model_ = clone(self.estimator).fit(X[idx], y[idx]); self.classes_ = self.model_.classes_
        return self
    def predict(self, X): return self.model_.predict(X)

X, y = make_classification(n_samples=5000, weights=[0.97, 0.03], n_informative=5, random_state=3)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
hgb = HistGradientBoostingClassifier(random_state=0)
models = {"HGB plain": hgb,
          "HGB class_weight=balanced": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
          "HGB + oversampling (CV-safe)": RandomOversampleClassifier(hgb)}
for name, m in models.items():
    s = cross_validate(m, X, y, cv=cv, scoring=["f1", "recall", "precision"])
    print(f"{name:<29} F1={s['test_f1'].mean():.3f} recall={s['test_recall'].mean():.3f} precision={s['test_precision'].mean():.3f}")
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import make_pipeline
    print("imblearn SMOTE + HGB F1:", cross_val_score(make_pipeline(SMOTE(random_state=0), hgb), X, y, cv=cv, scoring="f1").mean().round(3))
except ImportError:
    print("(pip install imbalanced-learn for the SMOTE and ADASYN pipelines)")
