# Day 057 · LightGBM and CatBoost — LightGBM with native categorical features
# Run: python example_1.py

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
n = 8000
df = pd.DataFrame({"city": rng.choice([f"c{i}" for i in range(40)], n), "plan": rng.choice(["basic", "pro", "max"], n),
                   "tenure": rng.integers(1, 60, n), "monthly": rng.gamma(3, 300, n)})
city_risk = {f"c{i}": rng.uniform(-1, 1) for i in range(40)}
logit = -1 + df.city.map(city_risk) * 1.5 - 0.04 * df.tenure + (df.plan == "basic") * 0.8
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
for c in ["city", "plan"]:
    df[c] = df[c].astype("category")
model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0)
print("LightGBM CV AUC (native categoricals):", cross_val_score(model, df, y, cv=5, scoring="roc_auc").mean().round(4))
