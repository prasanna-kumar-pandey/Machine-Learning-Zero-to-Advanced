# Day 101 · How to Approach Any ML Problem: The Complete Checklist — Error analysis: look at where the model fails
# Run: python example_2.py

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

digits = load_digits()
pred = cross_val_predict(LogisticRegression(max_iter=3000), digits.data, digits.target, cv=5)
proba = cross_val_predict(LogisticRegression(max_iter=3000), digits.data, digits.target, cv=5, method="predict_proba")
errors = pd.DataFrame({"true": digits.target, "pred": pred, "confidence": proba.max(1)})[pred != digits.target]
print(f"{len(errors)} errors out of {len(pred)}")
print("most common confusions:\n", errors.groupby(["true", "pred"]).size().sort_values(ascending=False).head(5).to_string())
worst = errors.sort_values("confidence", ascending=False).iloc[0]
print(f"\nmost confident mistake: a true {worst.true} predicted as {worst.pred} with {worst.confidence:.0%} confidence")
img = digits.images[worst.name]
print("\n".join("".join(" .:-=+*#%@"[int(v / 16 * 9)] for v in row) for row in img), "\n-> label noise? A genuinely ambiguous digit? Check it!")
