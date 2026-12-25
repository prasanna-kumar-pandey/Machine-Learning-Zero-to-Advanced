# Day 080 · Online and Incremental Learning

_Special Topics_

## When the data doesn't fit in memory, or keeps arriving
- **Out-of-core** learning: train on chunks of data streamed from disk.
- **Online learning**: update the model with each new sample or batch (stock ticks, sensor streams, clicks).
- **Concept drift**: the relationship between inputs and outputs changes over time, so the model must keep adapting.

## sklearn models with `partial_fit`
`SGDClassifier`, `SGDRegressor`, `PassiveAggressiveClassifier`, `MultinomialNB`, `Perceptron`, `MiniBatchKMeans`, `IncrementalPCA`

Pair them with `HashingVectorizer` for streaming text, because it needs no vocabulary fitting.

## Evaluating a stream: prequential ("test-then-train")
For each new batch: **predict first, then learn** from it.

Libraries for streaming ML: **River**.

## Examples

### Example 1: Out-of-core training with partial_fit  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=100_000, n_features=20, n_informative=8, random_state=0)
X_test, y_test = X[-10_000:], y[-10_000:]
clf, scaler = SGDClassifier(loss="log_loss", random_state=0), StandardScaler()
for i, start in enumerate(range(0, 90_000, 10_000)):         # pretend each chunk was read from disk
    Xc, yc = X[start:start + 10_000], y[start:start + 10_000]
    scaler.partial_fit(Xc)
    clf.partial_fit(scaler.transform(Xc), yc, classes=[0, 1])
    if i % 2 == 0:
        print(f"after chunk {i + 1}: test accuracy = {clf.score(scaler.transform(X_test), y_test):.4f}")
```

### Example 2: Concept drift: a static model vs an online model  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Streaming text with HashingVectorizer and drift detection  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

vec = HashingVectorizer(n_features=2 ** 16, alternate_sign=False)
clf = SGDClassifier(loss="log_loss", random_state=0)
rng = np.random.default_rng(0)
spam_words = ["win", "free", "prize", "offer", "click"]; ham_words = ["meeting", "notes", "lab", "project", "exam"]
new_spam = ["crypto", "airdrop", "wallet", "bonus", "token"]
errors = []
for t in range(40):
    spam_vocab = spam_words if t < 20 else new_spam           # spammers change tactics at t = 20
    labels = rng.integers(0, 2, 50)
    texts = [" ".join(rng.choice(spam_vocab if lab else ham_words, 4)) for lab in labels]
    Xb = vec.transform(texts)
    if t > 0:
        err = 1 - clf.score(Xb, labels); errors.append(err)
        if len(errors) > 3 and err > 2 * np.mean(errors[-4:-1]) + 0.05:
            print(f"⚠️ drift detected at batch {t}: error jumped to {err:.2f}")
    clf.partial_fit(Xb, labels, classes=[0, 1])
print("error rate in the last 5 batches (after adapting):", np.round(errors[-5:], 2))
```

## Practice

1. Use IncrementalPCA to reduce a dataset that you read in 10 chunks.
2. Add a sliding-window retraining strategy and compare it with plain partial_fit.
3. Install `river` and run its ADWIN drift detector on the drift example.

---

[⬅ Day 079](../Day-079-Reinforcement-Learning-Basics-Bandits-and-Q-Learning/README.md) · [🏠 Home](../README.md) · [Day 081 ➡](../Day-081-The-Perceptron-The-First-Neural-Network/README.md)
