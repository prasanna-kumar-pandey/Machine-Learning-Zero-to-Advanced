# Day 031 · Train/Validation/Test Splits and Data Leakage — Target leakage: a feature that's too good to be true
# Run: python example_2.py

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 3000
df = pd.DataFrame({"amount": rng.gamma(2, 2000, n), "hour": rng.integers(0, 24, n), "foreign": rng.integers(0, 2, n)})
fraud = (rng.random(n) < 0.02 + 0.08 * df.foreign + 0.0000035 * df.amount).astype(int)
df["chargeback_filed"] = fraud & (rng.random(n) < 0.95)    # this only happens AFTER fraud is discovered!
X_tr, X_te, y_tr, y_te = train_test_split(df, fraud, stratify=fraud, random_state=0)
for cols in [list(df.columns), ["amount", "hour", "foreign"]]:
    m = RandomForestClassifier(random_state=0).fit(X_tr[cols], y_tr)
    print(f"features {cols}: test accuracy on fraud cases = {m.score(X_te[cols][y_te == 1], y_te[y_te == 1]):.2f}")
print("The first model looks perfect but is useless: chargebacks aren't known at prediction time.")
