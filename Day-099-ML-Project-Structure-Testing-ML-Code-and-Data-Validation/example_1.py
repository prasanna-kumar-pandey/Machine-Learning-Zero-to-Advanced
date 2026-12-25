# Day 099 · ML Project Structure, Testing ML Code and Data Validation — Data validation with a simple schema
# Run: python example_1.py

import numpy as np
import pandas as pd

SCHEMA = {
    "customer_id": {"dtype": "int", "unique": True},
    "age": {"dtype": "int", "min": 18, "max": 100},
    "plan": {"dtype": "object", "allowed": {"basic", "pro", "max"}},
    "monthly_bill": {"dtype": "float", "min": 0, "nullable": False},
}
def validate(df):
    errors = []
    for col, rules in SCHEMA.items():
        if col not in df: errors.append(f"missing column: {col}"); continue
        s = df[col]
        if rules.get("unique") and s.duplicated().any(): errors.append(f"{col}: {s.duplicated().sum()} duplicates")
        if "min" in rules and (s < rules["min"]).any(): errors.append(f"{col}: values below {rules['min']}")
        if "max" in rules and (s > rules["max"]).any(): errors.append(f"{col}: values above {rules['max']}")
        if "allowed" in rules and not set(s.dropna()) <= rules["allowed"]: errors.append(f"{col}: unexpected {set(s.dropna()) - rules['allowed']}")
        if rules.get("nullable") is False and s.isna().any(): errors.append(f"{col}: {s.isna().sum()} nulls")
    return errors

good = pd.DataFrame({"customer_id": [1, 2, 3], "age": [25, 40, 61], "plan": ["basic", "pro", "max"], "monthly_bill": [199.0, 499.0, 999.0]})
bad = pd.DataFrame({"customer_id": [1, 1, 3], "age": [17, 40, 130], "plan": ["basic", "PRO", "max"], "monthly_bill": [199.0, np.nan, -5.0]})
print("good:", validate(good) or "✅ valid")
print("bad :", *validate(bad), sep="\n  ❌ ")
