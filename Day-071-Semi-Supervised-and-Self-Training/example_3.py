# Day 071 · Semi-Supervised and Self-Training — Active learning: label the most uncertain samples first
# Run: python example_3.py

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X_pool, X_te, y_pool, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
rng = np.random.default_rng(0)
for strategy in ["random", "uncertainty"]:
    labelled = list(rng.choice(len(X_pool), 20, replace=False))
    for rnd in range(8):
        m = LogisticRegression(max_iter=3000).fit(X_pool[labelled], y_pool[labelled])
        unl = np.setdiff1d(np.arange(len(X_pool)), labelled)
        if strategy == "random":
            pick = rng.choice(unl, 20, replace=False)
        else:
            margin = np.sort(m.predict_proba(X_pool[unl]), axis=1)
            pick = unl[np.argsort(margin[:, -1] - margin[:, -2])[:20]]   # smallest margin = most confused
        labelled += list(pick)
    print(f"{strategy:<12} after labelling {len(labelled)} samples: test accuracy = {m.score(X_te, y_te):.3f}")
