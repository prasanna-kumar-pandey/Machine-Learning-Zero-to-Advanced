# Day 008 · Pandas Selection, Filtering and Sorting

_Foundations_

## Selecting data
| Syntax | Selects by |
|--------|------------|
| `df["col"]`, `df[["a", "b"]]` | column name(s) |
| `df.loc[rows, cols]` | **labels** (the end of a slice is included) |
| `df.iloc[rows, cols]` | **positions** (the end of a slice is excluded) |
| `df.at[label, col]`, `df.iat[i, j]` | a single value, quickly |

## Filtering
```python
df[df["cgpa"] > 8]
df[(df["branch"] == "EE") & (df["cgpa"] > 8)]
df[df["city"].isin(["Delhi", "Pune"])]
df.query("cgpa > 8 and branch == 'EE'")
df[df["name"].str.startswith("A")]
```
## Sorting and ranking
`sort_values(by=[...], ascending=[...])`, `sort_index()`, `nlargest(n, col)`, `nsmallest`, `rank()`

⚠️ Avoid **chained assignment** like `df[df.a > 1]["b"] = 0`. Use `df.loc[df.a > 1, "b"] = 0`.

## Examples

### Example 1: loc, iloc and conditions  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Sorting, ranking and top-N  ([`example_2.py`](example_2.py))

```python
import pandas as pd
from sklearn.datasets import load_diabetes

df = load_diabetes(as_frame=True, scaled=False).frame
print(df.sort_values(["sex", "target"], ascending=[True, False]).head(4)[["age", "sex", "bmi", "target"]])
print(df.nlargest(3, "bmi")[["age", "bmi", "target"]])
df["target_rank"] = df["target"].rank(ascending=False)
print(df[["target", "target_rank"]].head())
print("patients with bmi above the 90th percentile:", (df.bmi > df.bmi.quantile(0.9)).sum())
```

### Example 3: String and isin filters  ([`example_3.py`](example_3.py))

```python
import pandas as pd

emails = pd.DataFrame({"sender": ["boss@company.com", "win@lottery.biz", "mom@gmail.com", "offers@shop.biz"],
                       "subject": ["Project review", "YOU WON ₹10,00,000", "Dinner?", "Flat 90% OFF"]})
emails["suspicious"] = (emails["sender"].str.endswith(".biz") |
                        emails["subject"].str.contains(r"WON|OFF|₹", regex=True))
print(emails)
print(emails[emails["sender"].str.split("@").str[1].isin(["gmail.com", "company.com"])])
print(emails["subject"].str.lower().str.len())
```

## Practice

1. Find the 5 wines with the highest alcohol content and print 3 columns for each.
2. Select every patient over 50 with a BMI over 30 using `query`.
3. Explain why `df.loc[0:2]` and `df.iloc[0:2]` can return a different number of rows.

---

[⬅ Day 007](../Day-007-Pandas-Series-and-DataFrame-Basics/README.md) · [🏠 Home](../README.md) · [Day 009 ➡](../Day-009-Pandas-GroupBy-Aggregation-Pivot-and-Merge/README.md)
