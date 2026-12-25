# Day 008 · Pandas Selection, Filtering and Sorting — loc, iloc and conditions
# Run: python example_1.py

import pandas as pd

df = pd.DataFrame({"name": ["Asha", "Ravi", "Meera", "Kiran", "Zoya"],
                   "branch": ["EE", "CS", "EE", "ME", "CS"],
                   "cgpa": [9.1, 8.4, 8.9, 7.6, 9.4],
                   "age": [21, 22, 20, 23, 21]}).set_index("name")
print(df.loc["Meera"], "\n")
print(df.loc["Ravi":"Kiran", ["cgpa", "age"]])
print(df.iloc[0:2, 0:2])
print(df[(df.branch == "EE") & (df.cgpa > 9)])
print(df.query("age <= 21 and cgpa > 9"))
df.loc[df.cgpa < 8, "branch"] = "ME (probation)"
print(df)
