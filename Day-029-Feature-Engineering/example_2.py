# Day 029 · Feature Engineering — Group aggregates and customer-level features
# Run: python example_2.py

import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
tx = pd.DataFrame({"customer": rng.choice(["C1", "C2", "C3", "C4"], 40),
                   "amount": rng.gamma(2, 500, 40).round(0),
                   "time": pd.date_range("2026-11-01", periods=40, freq="17h")})
feats = tx.groupby("customer").agg(n_tx=("amount", "size"), total=("amount", "sum"), avg=("amount", "mean"),
                                   max_tx=("amount", "max"), last_tx=("time", "max"))
feats["days_since_last"] = (pd.Timestamp("2026-11-30") - feats.last_tx).dt.days
print(feats.round(1))
tx["amount_vs_customer_avg"] = tx.amount / tx.groupby("customer").amount.transform("mean")
print("\nunusually large transactions (> 2.5x the customer's average):")
print(tx[tx.amount_vs_customer_avg > 2.5])
