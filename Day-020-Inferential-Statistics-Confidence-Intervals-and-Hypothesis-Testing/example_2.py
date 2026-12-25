# Day 020 · Inferential Statistics: Confidence Intervals and Hypothesis Testing — Comparing groups: t-test, ANOVA and Mann-Whitney
# Run: python example_2.py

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
