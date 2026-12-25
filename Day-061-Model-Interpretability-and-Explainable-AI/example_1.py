# Day 061 · Model Interpretability and Explainable AI — Partial dependence and ICE plots
# Run: python example_1.py

import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import PartialDependenceDisplay, partial_dependence

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data, data.target
model = HistGradientBoostingRegressor(random_state=0).fit(X, y)
pd_res = partial_dependence(model, X, ["bmi"], grid_resolution=8, method="brute")
for v, p in zip(pd_res["grid_values"][0], pd_res["average"][0]):
    print(f"bmi={v:5.1f} -> average predicted progression {p:6.1f}")
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
PartialDependenceDisplay.from_estimator(model, X, ["bmi", "bp", "s5"], kind="both", subsample=60, ax=ax, random_state=0)
fig.suptitle("PDP (thick line) + ICE (thin lines)"); fig.tight_layout(); plt.show()
