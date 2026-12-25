# Day 100 · Responsible AI: Fairness, Bias, Privacy and Ethics — Measuring fairness across groups
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 6000
group = rng.choice(["A", "B"], n, p=[0.7, 0.3])
income = np.where(group == "A", rng.normal(60, 15, n), rng.normal(48, 15, n))   # historical inequality
credit = rng.normal(650, 60, n)
repaid = (0.03 * income + 0.01 * credit + rng.normal(0, 1, n) > 8.3).astype(int)
X = np.column_stack([income, credit])
pred = LogisticRegression(max_iter=1000).fit(X, repaid).predict(X)
df = pd.DataFrame({"group": group, "y": repaid, "pred": pred})
rows = []
for g, d in df.groupby("group"):
    rows.append({"group": g, "approval_rate": d.pred.mean(), "TPR (recall)": d.pred[d.y == 1].mean(), "FPR": d.pred[d.y == 0].mean()})
res = pd.DataFrame(rows).set_index("group").round(3)
print(res)
print("disparate impact ratio (B/A):", round(res.approval_rate["B"] / res.approval_rate["A"], 3), "(the 80% rule needs ≥ 0.8)")
print("equal opportunity gap:", round(abs(res["TPR (recall)"]["A"] - res["TPR (recall)"]["B"]), 3))
