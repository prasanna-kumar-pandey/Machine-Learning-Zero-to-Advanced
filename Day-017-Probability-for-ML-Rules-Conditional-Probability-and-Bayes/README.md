# Day 017 · Probability for ML: Rules, Conditional Probability and Bayes

_Foundations_

## Basics
- `0 ≤ P(A) ≤ 1`. The complement: `P(not A) = 1 − P(A)`.
- **Union**: `P(A ∪ B) = P(A) + P(B) − P(A ∩ B)`
- **Conditional**: `P(A|B) = P(A ∩ B) / P(B)`
- **Independence**: `P(A ∩ B) = P(A)P(B)`
- **Law of total probability**: `P(B) = Σ P(B|Aᵢ)P(Aᵢ)`

## Bayes' theorem (the foundation of Naive Bayes and Bayesian ML)
```
P(H | E) = P(E | H) · P(H) / P(E)
posterior = likelihood × prior / evidence
```
**The base-rate fallacy:** a 99% accurate test for a rare disease still produces mostly false positives!

## Random variables
- **Discrete**: has a PMF. **Continuous**: has a PDF.
- **Expectation** `E[X]`, **variance** `Var(X) = E[(X − μ)²]`.
- **Joint**, **marginal** and **conditional** distributions.

## In ML
Classifiers output probabilities, losses come from likelihoods, uncertainty is estimated, and generative models learn P(X).

## Examples

### Example 1: Simulating probability rules  ([`example_1.py`](example_1.py))

```python
import numpy as np

rng = np.random.default_rng(0)
n = 200_000
die1, die2 = rng.integers(1, 7, n), rng.integers(1, 7, n)
A = (die1 + die2) == 7
B = die1 == 3
print(f"P(sum=7) ≈ {A.mean():.4f} (exact 1/6 = {1/6:.4f})")
print(f"P(die1=3) ≈ {B.mean():.4f}")
print(f"P(sum=7 | die1=3) ≈ {A[B].mean():.4f} (exact 1/6)")
print(f"P(A and B) ≈ {(A & B).mean():.4f} vs P(A)P(B) = {A.mean() * B.mean():.4f} -> independent")
C = (die1 + die2) >= 10
print(f"P(sum≥10 | die1=3) = {C[B].mean():.4f} vs P(sum≥10) = {C.mean():.4f} -> NOT independent")
```

### Example 2: Bayes' theorem: medical test and transformer fault alarm  ([`example_2.py`](example_2.py))

```python
def bayes(prior, sensitivity, specificity):
    p_pos = sensitivity * prior + (1 - specificity) * (1 - prior)
    return sensitivity * prior / p_pos

for prior in [0.001, 0.01, 0.1, 0.5]:
    post = bayes(prior, sensitivity=0.99, specificity=0.99)
    print(f"disease prevalence {prior:>6.1%} -> P(disease | positive test) = {post:6.1%}")

# The fault detector fires. How likely is a real fault?
p = bayes(prior=0.02, sensitivity=0.95, specificity=0.97)
print(f"\nTransformer alarm: P(real fault | alarm) = {p:.1%}. Most alarms are false, so ML needs good precision!")
p2 = bayes(prior=p, sensitivity=0.95, specificity=0.97)
print(f"After a SECOND independent alarm: {p2:.1%}  (yesterday's posterior becomes today's prior)")
```

### Example 3: Expectation and variance of random variables  ([`example_3.py`](example_3.py))

```python
import numpy as np

values = np.array([0, 1, 2, 3])
probs = np.array([0.5, 0.3, 0.15, 0.05])        # faults per day on a feeder
E = (values * probs).sum()
Var = ((values - E) ** 2 * probs).sum()
print(f"E[X] = {E}, Var(X) = {Var:.3f}, SD = {np.sqrt(Var):.3f}")
sim = np.random.default_rng(1).choice(values, size=100_000, p=probs)
print(f"simulated mean = {sim.mean():.3f}, var = {sim.var():.3f}")
print("E[aX + b] = aE[X] + b:", 3 * E + 2, "≈", (3 * sim + 2).mean().round(3))
```

## Practice

1. Simulate the Monty Hall problem and show that switching wins 2/3 of the time.
2. A spam filter flags 90% of spam and 5% of ham, and 20% of email is spam. What's P(spam | flagged)?
3. Estimate π by randomly throwing points into a square.

---

[⬅ Day 016](../Day-016-Optimization-Gradient-Descent-and-Its-Variants/README.md) · [🏠 Home](../README.md) · [Day 018 ➡](../Day-018-Probability-Distributions-and-the-Central-Limit-Theorem/README.md)
