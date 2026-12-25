# Day 026 · Encoding Categorical Variables — Frequency encoding and target encoding (done the safe way)
# Run: python example_2.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

rng = np.random.default_rng(0)
n = 2000
city = rng.choice([f"city_{i}" for i in range(60)], n)
risk = {c: rng.uniform(0.05, 0.6) for c in np.unique(city)}
y = (rng.random(n) < np.vectorize(risk.get)(city)).astype(int)
df = pd.DataFrame({"city": city, "churn": y})
df["city_freq"] = df["city"].map(df["city"].value_counts(normalize=True))
te = TargetEncoder(target_type="binary", random_state=0)                # cross-fitted internally
df["city_te"] = te.fit_transform(df[["city"]], df["churn"]).ravel()
print(df.head())
print("correlation with churn: freq =", df.city_freq.corr(df.churn).round(3), "| target-encoded =", df.city_te.corr(df.churn).round(3))
