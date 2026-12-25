# Day 020 · Inferential Statistics: Confidence Intervals and Hypothesis Testing

_Foundations_

## From sample to population
A **standard error** `SE = s / √n`. A **95% confidence interval** for the mean is `x̄ ± t* · SE`.

## The hypothesis testing recipe
1. **H₀** (null: no effect) vs **H₁** (alternative).
2. Choose α (usually 0.05).
3. Compute a **test statistic** and its **p-value** = P(data at least this extreme | H₀ is true).
4. If p < α, **reject H₀**.

| Test | Use it to compare |
|------|-------------------|
| One-sample t-test | a mean against a known value |
| Two-sample t-test (Welch) | the means of two groups |
| Paired t-test | before/after on the same subjects |
| **ANOVA** | the means of 3 or more groups |
| **Chi-square** | two categorical variables (independence) |
| Mann-Whitney U | two groups, non-parametric |
| Shapiro-Wilk | whether data is normal |

## Errors
- **Type I**: a false positive (α).
- **Type II**: a false negative (β). **Power** = 1 − β.

In ML, use these tests to **compare models**, run **A/B tests**, select features (chi², ANOVA F-test) and detect drift.

## Examples

### Example 1: Confidence interval and a one-sample t-test  ([`example_1.py`](example_1.py))

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(3)
battery_life = rng.normal(9.6, 1.2, 25)                 # hours; the company claims 10 h
mean, se = battery_life.mean(), stats.sem(battery_life)
ci = stats.t.interval(0.95, df=len(battery_life) - 1, loc=mean, scale=se)
print(f"sample mean = {mean:.2f} h, 95% CI = ({ci[0]:.2f}, {ci[1]:.2f})")
t, p = stats.ttest_1samp(battery_life, popmean=10)
print(f"t = {t:.3f}, p = {p:.4f} ->", "reject the claim (mean ≠ 10)" if p < 0.05 else "not enough evidence against 10 h")
```

### Example 2: Comparing groups: t-test, ANOVA and Mann-Whitney  ([`example_2.py`](example_2.py))

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(5)
model_a = rng.normal(0.86, 0.02, 10)       # accuracy across 10 CV folds
model_b = rng.normal(0.88, 0.02, 10)
t, p = stats.ttest_rel(model_b, model_a)     # paired: the same folds
print(f"paired t-test model B vs A: t={t:.2f}, p={p:.4f}")
print("Mann-Whitney U p =", round(stats.mannwhitneyu(model_a, model_b).pvalue, 4))
ee, cs, me = rng.normal(7.9, 0.6, 30), rng.normal(8.2, 0.6, 30), rng.normal(7.8, 0.6, 30)
F, p = stats.f_oneway(ee, cs, me)
print(f"ANOVA CGPA across branches: F={F:.2f}, p={p:.4f}")
print("Shapiro normality p (model A):", round(stats.shapiro(model_a).pvalue, 3))
```

### Example 3: Chi-square test of independence and an A/B test  ([`example_3.py`](example_3.py))

```python
import numpy as np
from scipy import stats

#                 clicked, not clicked
table = np.array([[120, 880],     # old button (A)
                  [165, 835]])    # new button (B)
chi2, p, dof, expected = stats.chi2_contingency(table)
print(f"chi2={chi2:.2f}, p={p:.4f}, dof={dof}")
print("click rates: A =", table[0, 0] / table[0].sum(), "| B =", table[1, 0] / table[1].sum())
print("Decision:", "B is significantly better -> ship it" if p < 0.05 else "no significant difference")
print("expected counts if there were no effect:\n", expected.round(1))
```

## Practice

1. Test whether the mean petal length differs between versicolor and virginica.
2. Run a chi-square test on two categorical columns of any dataset.
3. Simulate 1000 A/A tests (no real difference) and count how many have p < 0.05.

---

[⬅ Day 019](../Day-019-Descriptive-Statistics-Correlation-and-Covariance/README.md) · [🏠 Home](../README.md) · [Day 021 ➡](../Day-021-Information-Theory-and-Maximum-Likelihood/README.md)
