# Day 071 · Semi-Supervised and Self-Training

_Unsupervised Learning_

## When labels are expensive
Labelling needs experts (doctors, engineers), but unlabelled data is cheap. **Semi-supervised learning** uses a few labels plus lots of unlabelled data.

| Method | Idea |
|--------|------|
| **Self-training** | train on the labelled data → predict the unlabelled data → add the **confident** predictions as pseudo-labels → repeat |
| **Label propagation / spreading** | build a similarity graph and let the labels flow to their neighbours |
| Co-training | two models on different feature views teach each other |
| Consistency regularisation | deep learning (FixMatch): predictions should stay the same under augmentation |

## Related ideas
- **Active learning**: the model *asks* a human to label the most uncertain samples.
- **Weak supervision**: noisy labels from rules or heuristics (Snorkel).

In sklearn, mark unlabelled samples with **y = −1**.

## Examples

### Example 1: Label spreading with only 10 labels  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
rng = np.random.default_rng(0)
labelled = np.concatenate([rng.choice(np.flatnonzero(y == c), 1, replace=False) for c in range(10)])   # 1 per digit
y_partial = np.full_like(y, -1); y_partial[labelled] = y[labelled]
sup = SVC(gamma=0.001).fit(X[labelled], y[labelled])
print("supervised on 10 labels only:", round(sup.score(X, y), 3))
ls = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2).fit(X, y_partial)
print("label spreading (10 labels + 1787 unlabelled):", round((ls.transduction_ == y).mean(), 3))
```

### Example 2: Self-training classifier  ([`example_2.py`](example_2.py))

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
rng = np.random.default_rng(1)
for frac in [0.02, 0.05, 0.2]:
    y_part = y_tr.copy(); y_part[rng.random(len(y_tr)) > frac] = -1
    known = y_part != -1
    base = make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))
    sup = base.fit(X_tr[known], y_tr[known]).score(X_te, y_te)
    st = SelfTrainingClassifier(make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)), threshold=0.9).fit(X_tr, y_part)
    print(f"labels={known.sum():>3} supervised only={sup:.3f} self-training={st.score(X_te, y_te):.3f}")
```

### Example 3: Active learning: label the most uncertain samples first  ([`example_3.py`](example_3.py))

```python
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
```

## Practice

1. Plot accuracy against the number of labels for supervised vs label spreading.
2. Lower the self-training threshold to 0.6. Does adding wrong pseudo-labels hurt?
3. Design an active-learning loop for labelling power-quality disturbance waveforms.

---

[⬅ Day 070](../Day-070-Association-Rules-and-Market-Basket-Analysis/README.md) · [🏠 Home](../README.md) · [Day 072 ➡](../Day-072-Time-Series-Basics-Trend-Seasonality-and-Stationarity/README.md)
