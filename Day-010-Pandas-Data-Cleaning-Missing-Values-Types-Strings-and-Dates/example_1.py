# Day 010 · Pandas Data Cleaning: Missing Values, Types, Strings and Dates — Cleaning a messy dataset
# Run: python example_1.py

import pandas as pd
import numpy as np

raw = pd.DataFrame({
    "name": [" asha ", "RAVI", "Meera", "Meera", None],
    "gender": ["F", "male", "female", "female", "M"],
    "salary": ["52,000", "61000", "n/a", "n/a", "45000"],
    "joined": ["2024-01-15", "15/03/2023", "2022-07-01", "2022-07-01", "2021-11-30"],
})
df = raw.drop_duplicates().copy()
df["name"] = df["name"].str.strip().str.title().fillna("Unknown")
df["gender"] = df["gender"].str.lower().map({"f": "F", "female": "F", "m": "M", "male": "M"})
df["salary"] = pd.to_numeric(df["salary"].str.replace(",", ""), errors="coerce")
df["salary"] = df["salary"].fillna(df["salary"].median())
df["joined"] = pd.to_datetime(df["joined"], format="mixed", dayfirst=True)
print(df, df.dtypes, sep="\n")
