# Day 100 · Responsible AI: Fairness, Bias, Privacy and Ethics — Mitigation: group-specific thresholds for equal opportunity
# Run: python example_2.py

import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 6000
group = rng.choice([0, 1], n, p=[0.7, 0.3])
income = np.where(group == 0, rng.normal(60, 15, n), rng.normal(48, 15, n))
credit = rng.normal(650, 60, n)
y = (0.03 * income + 0.01 * credit + rng.normal(0, 1, n) > 8.3).astype(int)
scores = LogisticRegression(max_iter=1000).fit(np.column_stack([income, credit]), y).predict_proba(np.column_stack([income, credit]))[:, 1]
tpr = lambda g, t: (scores[(group == g) & (y == 1)] >= t).mean()
target = tpr(0, 0.5)
thresholds = {0: 0.5, 1: min(np.linspace(0.05, 0.95, 181), key=lambda t: abs(tpr(1, t) - target))}
for g in [0, 1]:
    print(f"group {g}: threshold={thresholds[g]:.2f} TPR={tpr(g, thresholds[g]):.3f} approval={(scores[group == g] >= thresholds[g]).mean():.3f}")
print("Equal opportunity now holds, but it's a policy choice that should be discussed with stakeholders.")
