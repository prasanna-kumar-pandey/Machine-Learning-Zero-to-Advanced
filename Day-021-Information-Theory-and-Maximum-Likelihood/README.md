# Day 021 · Information Theory and Maximum Likelihood

_Foundations_

## Entropy: measuring uncertainty
`H(p) = −Σ pᵢ log₂ pᵢ` (in bits).
- A fair coin has 1 bit. A biased coin (0.9/0.1) has 0.47 bits. A certain outcome has 0.
- **Decision trees** split on features that reduce entropy the most. That reduction is called **information gain**.

## Cross-entropy: the classification loss
`H(p, q) = −Σ pᵢ log qᵢ`, where p is the true distribution and q is the predicted one.
- **Log loss / binary cross-entropy**: `−[y log ŷ + (1 − y) log(1 − ŷ)]`.
- Confident **wrong** predictions are punished very heavily.

## KL divergence
`KL(p || q) = Σ p log(p/q) = H(p, q) − H(p)`. It's ≥ 0 and isn't symmetric. It's used in VAEs, t-SNE, drift detection and knowledge distillation.

## Mutual information
How much knowing X tells you about Y. It captures **non-linear** dependence and is used for feature selection.

## Maximum Likelihood Estimation (MLE)
Choose the parameters that make the observed data **most probable**.
- MSE comes from MLE under Gaussian noise.
- Cross-entropy comes from MLE under a Bernoulli or categorical model.
- **MAP** = MLE + a prior. The prior is what regularisation is.

## Examples

### Example 1: Entropy and information gain  ([`example_1.py`](example_1.py))

```python
import numpy as np

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()

for p in [[0.5, 0.5], [0.9, 0.1], [1.0, 0.0], [0.25] * 4]:
    print(f"distribution {p}: entropy = {entropy(p):.3f} bits")

# Information gain of splitting 10 emails (6 spam, 4 ham) on "contains 'free'"
parent = entropy([6 / 10, 4 / 10])
left, right = [5, 1], [1, 3]                    # [spam, ham] in each branch
child = (6 / 10) * entropy(np.array(left) / 6) + (4 / 10) * entropy(np.array(right) / 4)
print(f"parent entropy {parent:.3f}, weighted child entropy {child:.3f}, information gain = {parent - child:.3f}")
```

### Example 2: Cross-entropy loss and KL divergence  ([`example_2.py`](example_2.py))

```python
import numpy as np
from scipy.stats import entropy as kl
from sklearn.metrics import log_loss

y = np.array([1, 0, 1, 1])
for name, p in [("good", [0.9, 0.1, 0.8, 0.95]), ("unsure", [0.6, 0.4, 0.55, 0.6]), ("confidently wrong", [0.1, 0.9, 0.2, 0.05])]:
    p = np.array(p)
    manual = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    print(f"{name:<18} log loss = {manual:.4f} (sklearn {log_loss(y, p):.4f})")
P = np.array([0.7, 0.2, 0.1]); Q = np.array([0.5, 0.3, 0.2])
print(f"KL(P||Q) = {kl(P, Q):.4f}, KL(Q||P) = {kl(Q, P):.4f} -> not symmetric")
```

### Example 3: Maximum likelihood: finding the parameters that fit  ([`example_3.py`](example_3.py))

```python
import numpy as np
from scipy import optimize, stats

rng = np.random.default_rng(0)
data = rng.normal(loc=50, scale=8, size=200)

def neg_log_likelihood(params):
    mu, log_sigma = params
    return -stats.norm.logpdf(data, mu, np.exp(log_sigma)).sum()

res = optimize.minimize(neg_log_likelihood, x0=[0.0, 0.0])
print("MLE by optimisation: mu =", res.x[0].round(3), "sigma =", np.exp(res.x[1]).round(3))
print("closed form       : mu =", data.mean().round(3), "sigma =", data.std().round(3))
coin = rng.binomial(1, 0.3, 50)
ps = np.linspace(0.01, 0.99, 99)
ll = [np.sum(coin * np.log(p) + (1 - coin) * np.log(1 - p)) for p in ps]
print("coin MLE p =", ps[np.argmax(ll)], "| sample proportion =", coin.mean())
```

## Practice

1. Compute the entropy of the class distribution in each sklearn toy dataset.
2. Show that minimising MSE gives the same answer as Gaussian MLE for linear regression.
3. Compute the mutual information between each iris feature and the target with `mutual_info_classif`.

---

[⬅ Day 020](../Day-020-Inferential-Statistics-Confidence-Intervals-and-Hypothesis-Testing/README.md) · [🏠 Home](../README.md) · [Day 022 ➡](../Day-022-Loading-Data-from-Every-Source/README.md)
