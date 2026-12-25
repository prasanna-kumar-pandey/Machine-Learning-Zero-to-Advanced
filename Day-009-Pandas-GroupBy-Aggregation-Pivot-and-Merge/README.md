# Day 009 · Pandas GroupBy, Aggregation, Pivot and Merge

_Foundations_

## Split → Apply → Combine
```python
df.groupby("branch")["cgpa"].mean()
df.groupby(["branch", "year"]).agg(avg=("cgpa", "mean"), n=("cgpa", "size"))
df.groupby("branch")["cgpa"].transform("mean")   # same length as df, useful for features
```
## Reshaping
- `pivot_table(index, columns, values, aggfunc)` makes a spreadsheet-style summary.
- `melt` turns wide data into long data. `pivot` turns long into wide.
- `pd.crosstab(a, b)` builds a frequency table.

## Combining tables
| Function | Like SQL |
|----------|----------|
| `pd.merge(a, b, on="key", how="inner/left/right/outer")` | JOIN |
| `pd.concat([a, b])` | UNION (stacks rows) |
| `a.join(b)` | join on the index |

Check a merge with `validate="one_to_one"` and `indicator=True`.

## Examples

### Example 1: GroupBy and named aggregations  ([`example_1.py`](example_1.py))

```python
import pandas as pd
import numpy as np

rng = np.random.default_rng(0)
df = pd.DataFrame({"branch": rng.choice(["EE", "CS", "ME"], 60),
                   "year": rng.choice([1, 2, 3, 4], 60),
                   "cgpa": rng.normal(8, 0.8, 60).clip(5, 10).round(2)})
print(df.groupby("branch")["cgpa"].mean().round(2))
summary = df.groupby("branch").agg(avg=("cgpa", "mean"), best=("cgpa", "max"), students=("cgpa", "size"))
print(summary.round(2))
df["branch_avg"] = df.groupby("branch")["cgpa"].transform("mean")
df["above_branch_avg"] = df["cgpa"] > df["branch_avg"]
print(df.head().round(2))
```

### Example 2: Pivot tables, crosstab and melt  ([`example_2.py`](example_2.py))

```python
import pandas as pd

sales = pd.DataFrame({"month": ["Jan", "Jan", "Feb", "Feb", "Feb", "Mar"],
                      "region": ["North", "South", "North", "South", "North", "South"],
                      "units": [120, 90, 150, 110, 30, 95]})
pivot = sales.pivot_table(index="region", columns="month", values="units", aggfunc="sum", fill_value=0)
print(pivot[["Jan", "Feb", "Mar"]])
print(pd.crosstab(sales["region"], sales["month"], margins=True))
long = pivot.reset_index().melt(id_vars="region", var_name="month", value_name="units")
print(long.head())
```

### Example 3: Merging tables like SQL joins  ([`example_3.py`](example_3.py))

```python
import pandas as pd

students = pd.DataFrame({"roll": [1, 2, 3, 4], "name": ["Asha", "Ravi", "Meera", "Kiran"]})
marks = pd.DataFrame({"roll": [1, 2, 2, 5], "subject": ["ML", "ML", "DSP", "ML"], "score": [91, 78, 85, 66]})
print(pd.merge(students, marks, on="roll", how="inner"))
left = pd.merge(students, marks, on="roll", how="left", indicator=True)
print(left)
print("students with no marks:", left.loc[left["_merge"] == "left_only", "name"].tolist())
print(pd.concat([students, pd.DataFrame({"roll": [5], "name": ["Zoya"]})], ignore_index=True))
```

## Practice

1. Find the average target value for each `sex` group in the diabetes data.
2. Build a pivot table of the average electricity load per city and month.
3. Merge an orders table with a customers table and find the customers who have never ordered.

---

[⬅ Day 008](../Day-008-Pandas-Selection-Filtering-and-Sorting/README.md) · [🏠 Home](../README.md) · [Day 010 ➡](../Day-010-Pandas-Data-Cleaning-Missing-Values-Types-Strings-and-Dates/README.md)
