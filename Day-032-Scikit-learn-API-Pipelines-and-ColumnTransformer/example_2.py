# Day 032 · Scikit-learn API, Pipelines and ColumnTransformer — A custom transformer class
# Run: python example_2.py

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip each feature to the [low, high] percentiles learned on the training data."""
    def __init__(self, low=1, high=99):
        self.low, self.high = low, high
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.percentile(X, [self.low, self.high], axis=0)
        return self
    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 3))
y = X[:, 0] * 2 + rng.normal(size=300)
X[::25] *= 40                       # sensor glitches corrupt 4% of the rows AFTER y was measured
for name, pipe in [("Ridge", Ridge()), ("Clipper(5, 95) + Ridge", make_pipeline(OutlierClipper(5, 95), Ridge()))]:
    print(f"{name:<23} CV R² = {cross_val_score(pipe, X, y, cv=5).mean():.3f}")
print("parameters of the custom step:", OutlierClipper(low=5).get_params())
