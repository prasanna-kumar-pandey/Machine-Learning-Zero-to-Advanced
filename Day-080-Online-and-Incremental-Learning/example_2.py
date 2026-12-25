# Day 080 · Online and Incremental Learning — Concept drift: a static model vs an online model
# Run: python example_2.py

import numpy as np
from sklearn.linear_model import SGDClassifier

rng = np.random.default_rng(1)
def batch(t, n=500):
    X = rng.normal(size=(n, 2))
    angle = t * 0.06                                          # the true decision boundary slowly rotates
    y = (X @ np.array([np.cos(angle), np.sin(angle)]) > 0).astype(int)
    return X, y

static = SGDClassifier(random_state=0); online = SGDClassifier(random_state=0)
X0, y0 = batch(0); static.fit(X0, y0); online.partial_fit(X0, y0, classes=[0, 1])
for t in range(1, 31):
    X, y = batch(t)
    acc_s, acc_o = static.score(X, y), online.score(X, y)      # test first...
    online.partial_fit(X, y)                                  # ...then learn (prequential)
    if t % 5 == 0:
        print(f"batch {t:>2}: static model={acc_s:.3f}  online model={acc_o:.3f}")
