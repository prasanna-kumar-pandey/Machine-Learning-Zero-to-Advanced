# Day 007 · Pandas Series and DataFrame Basics — Series and DataFrames
# Run: python example_1.py

import pandas as pd

s = pd.Series([88, 92, 79], index=["Asha", "Ravi", "Meera"], name="marks")
print(s, "\nmean:", s.mean(), "| Ravi:", s["Ravi"])
df = pd.DataFrame({
    "name": ["Asha", "Ravi", "Meera", "Kiran"],
    "branch": ["EE", "CS", "EE", "ME"],
    "cgpa": [9.1, 8.4, 8.9, 7.6],
    "hostel": [True, False, True, True],
})
print(df)
print(df.dtypes)
df["cgpa_percent"] = df["cgpa"] * 9.5
df = df.rename(columns={"hostel": "in_hostel"})
print(df.drop(columns=["in_hostel"]))
