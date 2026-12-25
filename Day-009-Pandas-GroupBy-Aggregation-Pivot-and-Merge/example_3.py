# Day 009 · Pandas GroupBy, Aggregation, Pivot and Merge — Merging tables like SQL joins
# Run: python example_3.py

import pandas as pd

students = pd.DataFrame({"roll": [1, 2, 3, 4], "name": ["Asha", "Ravi", "Meera", "Kiran"]})
marks = pd.DataFrame({"roll": [1, 2, 2, 5], "subject": ["ML", "ML", "DSP", "ML"], "score": [91, 78, 85, 66]})
print(pd.merge(students, marks, on="roll", how="inner"))
left = pd.merge(students, marks, on="roll", how="left", indicator=True)
print(left)
print("students with no marks:", left.loc[left["_merge"] == "left_only", "name"].tolist())
print(pd.concat([students, pd.DataFrame({"roll": [5], "name": ["Zoya"]})], ignore_index=True))
