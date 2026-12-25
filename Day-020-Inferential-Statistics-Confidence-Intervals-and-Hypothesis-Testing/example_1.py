# Day 020 · Inferential Statistics: Confidence Intervals and Hypothesis Testing — Confidence interval and a one-sample t-test
# Run: python example_1.py

import numpy as np
from scipy import stats

rng = np.random.default_rng(3)
battery_life = rng.normal(9.6, 1.2, 25)                 # hours; the company claims 10 h
mean, se = battery_life.mean(), stats.sem(battery_life)
ci = stats.t.interval(0.95, df=len(battery_life) - 1, loc=mean, scale=se)
print(f"sample mean = {mean:.2f} h, 95% CI = ({ci[0]:.2f}, {ci[1]:.2f})")
t, p = stats.ttest_1samp(battery_life, popmean=10)
print(f"t = {t:.3f}, p = {p:.4f} ->", "reject the claim (mean ≠ 10)" if p < 0.05 else "not enough evidence against 10 h")
