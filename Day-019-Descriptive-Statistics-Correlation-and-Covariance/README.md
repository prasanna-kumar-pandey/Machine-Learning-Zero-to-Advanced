# Day 019 · Descriptive Statistics, Correlation and Covariance

_Foundations_

## Central tendency
- **Mean**: sensitive to outliers.
- **Median**: robust to outliers.
- **Mode**: the most frequent value.

## Spread
Range, **variance**, **standard deviation**, **IQR** (Q3 − Q1), MAD, coefficient of variation (σ/μ).

## Shape
- **Skewness**: above 0 means a long right tail (incomes). Below 0 means a long left tail.
- **Kurtosis**: how heavy the tails are.

## Relationships
- **Covariance**: the direction in which two variables move together (it depends on units).
- **Pearson correlation r** (−1 to 1): the strength of a **linear** relationship.
- **Spearman ρ**: a **monotonic** relationship based on ranks, robust to outliers.
- **Kendall τ**: another rank-based correlation.

⚠️ **Correlation is not causation.** Also, r = 0 does **not** mean there's no relationship (y = x² has r ≈ 0).
⚠️ **Anscombe's quartet**: four datasets with the same statistics and completely different shapes. Always plot your data!

## Examples

### Example 1: Mean vs median and spread  ([`example_1.py`](example_1.py))

```python
import numpy as np
from scipy import stats

salaries = np.array([25, 28, 30, 32, 35, 36, 40, 42, 45, 500])      # thousand ₹/month; one CEO
print("mean:", salaries.mean(), "| median:", np.median(salaries), "| mode:", stats.mode(salaries, keepdims=False).mode)
print("std:", salaries.std(ddof=1).round(1), "| IQR:", np.subtract(*np.percentile(salaries, [75, 25])))
print("skewness:", round(stats.skew(salaries), 2), "| kurtosis:", round(stats.kurtosis(salaries), 2))
print("coefficient of variation:", round(salaries.std() / salaries.mean(), 2))
print("without the outlier: mean", salaries[:-1].mean(), "median", np.median(salaries[:-1]))
```

### Example 2: Pearson vs Spearman and correlation is not everything  ([`example_2.py`](example_2.py))

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
x = rng.uniform(-3, 3, 200)
cases = {
    "linear":             2 * x + rng.normal(0, 1, 200),
    "monotonic (exp)":    np.exp(x) + rng.normal(0, 0.5, 200),
    "quadratic":          x ** 2 + rng.normal(0, 0.3, 200),
    "noise":              rng.normal(0, 1, 200),
}
for name, y in cases.items():
    print(f"{name:<18} pearson={stats.pearsonr(x, y)[0]:+.2f}  spearman={stats.spearmanr(x, y)[0]:+.2f}")
print("quadratic: r ≈ 0 even though y depends strongly on x!")
print("covariance matrix:\n", np.cov(x, cases["linear"]).round(2))
```

### Example 3: Anscombe's quartet  ([`example_3.py`](example_3.py))

```python
import numpy as np
import matplotlib.pyplot as plt

# The quartet data, typed in so it works offline
x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
ys = {"I": [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
      "II": [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
      "III": [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]}
x4 = [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8]
y4 = [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]
fig, axes = plt.subplots(1, 4, figsize=(14, 3))
for ax, (name, y), xs in zip(axes, list(ys.items()) + [("IV", y4)], [x, x, x, x4]):
    print(f"{name:<3} mean_y={np.mean(y):.2f} var_y={np.var(y, ddof=1):.2f} r={np.corrcoef(xs, y)[0, 1]:.3f}")
    ax.scatter(xs, y); ax.set_title(f"Dataset {name}")
fig.suptitle("Same statistics, completely different data -> always plot!"); fig.tight_layout()
plt.show()
```

## Practice

1. Find the 3 most correlated pairs of features in the wine dataset.
2. Compute the Spearman correlation by hand (rank both variables, then take Pearson of the ranks).
3. Explain one famous spurious correlation and why it isn't causal.

---

[⬅ Day 018](../Day-018-Probability-Distributions-and-the-Central-Limit-Theorem/README.md) · [🏠 Home](../README.md) · [Day 020 ➡](../Day-020-Inferential-Statistics-Confidence-Intervals-and-Hypothesis-Testing/README.md)
