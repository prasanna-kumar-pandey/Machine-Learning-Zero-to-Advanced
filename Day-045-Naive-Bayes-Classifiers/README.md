# Day 045 · Naive Bayes Classifiers

_Classification_

## The idea
Use **Bayes' theorem** with a "naive" assumption: the features are **independent given the class**.
```
P(class | x₁…xₙ) ∝ P(class) · Π P(xᵢ | class)
```
The assumption is usually false, yet it works surprisingly well, especially for **text**.

## Variants
| Variant | Features | Use |
|---------|----------|-----|
| **GaussianNB** | continuous, assumed normal within each class | sensors, measurements |
| **MultinomialNB** | counts (word counts, TF-IDF) | **text classification** |
| **BernoulliNB** | binary (word present or absent) | short texts |
| ComplementNB | counts | imbalanced text |
| CategoricalNB | categories | categorical data |

## Tips
- **Laplace smoothing** (`alpha=1`) stops a zero count from wiping out the whole probability.
- Work in **log probabilities** to avoid numerical underflow.
- It's extremely fast, needs little data, and gives a strong baseline. Its probabilities are poorly calibrated.

## Examples

### Example 1: Gaussian Naive Bayes from scratch  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

class GaussianNBScratch:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.mu = np.array([X[y == c].mean(0) for c in self.classes])
        self.var = np.array([X[y == c].var(0) + 1e-9 for c in self.classes])
        self.logprior = np.log(np.array([(y == c).mean() for c in self.classes]))
        return self
    def predict(self, X):
        ll = -0.5 * (np.log(2 * np.pi * self.var)[None] + (X[:, None, :] - self.mu[None]) ** 2 / self.var[None]).sum(-1)
        return self.classes[np.argmax(ll + self.logprior, axis=1)]

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
print("scratch accuracy:", (GaussianNBScratch().fit(X_tr, y_tr).predict(X_te) == y_te).mean().round(3))
print("sklearn accuracy:", round(GaussianNB().fit(X_tr, y_tr).score(X_te, y_te), 3))
```

### Example 2: Multinomial NB for text classification  ([`example_2.py`](example_2.py))

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.pipeline import make_pipeline

texts = ["transformer overheating oil leak", "breaker tripped overcurrent fault", "relay maintenance scheduled",
         "oil temperature high transformer alarm", "routine inspection completed ok", "fault on feeder line trip",
         "meeting about maintenance plan", "insulation failure fault detected", "monthly report submitted ok"]
labels = ["fault", "fault", "normal", "fault", "normal", "fault", "normal", "fault", "normal"]
for clf in [MultinomialNB(alpha=1.0), BernoulliNB()]:
    model = make_pipeline(CountVectorizer(), clf).fit(texts, labels)
    tests = ["transformer oil alarm", "inspection report ok", "line trip detected"]
    print(type(clf).__name__, dict(zip(tests, model.predict(tests).tolist())))
vec, nb = model.named_steps["countvectorizer"], make_pipeline(CountVectorizer(), MultinomialNB()).fit(texts, labels)[-1]
import numpy as np
words = np.array(vec.get_feature_names_out())
print("most 'fault' words:", words[np.argsort(nb.feature_log_prob_[0] - nb.feature_log_prob_[1])[::-1][:5]].tolist())
```

### Example 3: Why Laplace smoothing matters  ([`example_3.py`](example_3.py))

```python
import numpy as np

word_counts = {"spam": {"free": 20, "win": 15, "meeting": 0}, "ham": {"free": 2, "win": 1, "meeting": 30}}
totals = {c: sum(v.values()) for c, v in word_counts.items()}
vocab = 3
message = ["free", "meeting"]
for alpha in [0, 1]:
    out = {}
    for c in word_counts:
        probs = [(word_counts[c][w] + alpha) / (totals[c] + alpha * vocab) for w in message]
        out[c] = np.prod(probs) * 0.5
    print(f"alpha={alpha}: P(spam)∝{out['spam']:.5f}  P(ham)∝{out['ham']:.5f}")
print("Without smoothing, one unseen word ('meeting' never appears in spam) makes P(spam) exactly 0.")
```

## Practice

1. Build a sentiment classifier with MultinomialNB on 20 sentences you write yourself.
2. Compare GaussianNB and logistic regression on the wine dataset.
3. Explain why Naive Bayes works well even though its independence assumption is wrong.

---

[⬅ Day 044](../Day-044-K-Nearest-Neighbors-KNN/README.md) · [🏠 Home](../README.md) · [Day 046 ➡](../Day-046-Support-Vector-Machines-Linear-SVM/README.md)
