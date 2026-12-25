# Day 018 · Probability Distributions and the Central Limit Theorem

_Foundations_

## Discrete distributions
| Distribution | Models | Parameters |
|--------------|--------|------------|
| Bernoulli | one yes/no trial | p |
| Binomial | the number of successes in n trials | n, p |
| Poisson | the number of events in an interval (faults per day) | λ |
| Geometric | trials until the first success | p |
| Categorical / Multinomial | outcomes with several classes | p₁…p_k |

## Continuous distributions
| Distribution | Models | Parameters |
|--------------|--------|------------|
| Uniform | equally likely values | a, b |
| **Normal (Gaussian)** | natural variation, measurement noise | μ, σ |
| Exponential | the time between events | λ |
| Log-normal | skewed positive values (incomes, prices) | μ, σ |
| Beta | probabilities (between 0 and 1) | α, β |
| Student's t | small samples, heavy tails | ν |

## The normal 68-95-99.7 rule
About 68% of values lie within 1σ of the mean, 95% within 2σ and 99.7% within 3σ. Anything beyond 3σ is often treated as an outlier.

## Central Limit Theorem (CLT)
**Averages of many samples are roughly normal, whatever the original distribution.** This is why confidence intervals and t-tests work.

## Examples

### Example 1: Discrete distributions with scipy.stats  ([`example_1.py`](example_1.py))

```python
from scipy import stats

print("Binomial: 10 MCQs guessed at p=0.25")
for k in range(0, 6):
    print(f"  P({k} correct) = {stats.binom.pmf(k, 10, 0.25):.3f}")
print("  P(≥5 correct) =", round(stats.binom.sf(4, 10, 0.25), 4))
lam = 2
print(f"Poisson: faults/day with λ={lam}: P(0)={stats.poisson.pmf(0, lam):.3f}, P(≥5)={stats.poisson.sf(4, lam):.4f}")
print("Geometric: P(first defect on the 3rd item, p=0.1) =", round(stats.geom.pmf(3, 0.1), 4))
print("Exponential: mean time between failures 100h, P(fails within 24h) =", round(stats.expon.cdf(24, scale=100), 3))
```

### Example 2: The normal distribution and the 68-95-99.7 rule  ([`example_2.py`](example_2.py))

```python
import numpy as np
from scipy import stats

mu, sigma = 230, 5          # mains voltage readings
for k in [1, 2, 3]:
    p = stats.norm.cdf(mu + k * sigma, mu, sigma) - stats.norm.cdf(mu - k * sigma, mu, sigma)
    print(f"within ±{k}σ ({mu - k * sigma}-{mu + k * sigma} V): {p:.4f}")
print("P(voltage > 245 V) =", round(stats.norm.sf(245, mu, sigma), 5))
print("95th percentile voltage =", round(stats.norm.ppf(0.95, mu, sigma), 2))
readings = np.random.default_rng(0).normal(mu, sigma, 10_000)
z = (readings - mu) / sigma
print("share of |z| > 3 (outliers):", np.mean(np.abs(z) > 3).round(4))
```

### Example 3: Central Limit Theorem demonstration  ([`example_3.py`](example_3.py))

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(42)
population = rng.exponential(scale=10, size=1_000_000)          # very skewed
print(f"population: mean={population.mean():.2f}, skew={stats.skew(population):.2f}")
for n in [1, 5, 30, 100]:
    means = rng.choice(population, size=(5000, n)).mean(axis=1)
    print(f"n={n:<4} sample-mean distribution: mean={means.mean():6.2f} sd={means.std():5.2f} "
          f"(theory {population.std() / np.sqrt(n):5.2f}) skew={stats.skew(means):5.2f}")
print("As n grows, the skew goes to 0: the averages become normal.")
```

## Practice

1. Plot the PDF of normal distributions with different μ and σ on one figure.
2. Fit a normal distribution to some data with `stats.norm.fit` and run a Q-Q plot.
3. Simulate the CLT starting from a uniform distribution.

---

[⬅ Day 017](../Day-017-Probability-for-ML-Rules-Conditional-Probability-and-Bayes/README.md) · [🏠 Home](../README.md) · [Day 019 ➡](../Day-019-Descriptive-Statistics-Correlation-and-Covariance/README.md)
