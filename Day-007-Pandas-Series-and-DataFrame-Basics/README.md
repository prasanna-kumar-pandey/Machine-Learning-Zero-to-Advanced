# Day 007 · Pandas Series and DataFrame Basics

_Foundations_

## Pandas: Excel inside Python
- A **Series** is a 1D labelled array, like one column.
- A **DataFrame** is a 2D table of columns, each with its own type.

## Creating and loading
`pd.DataFrame(dict)`, `pd.read_csv`, `read_excel`, `read_json`, `read_sql`, `read_parquet`. Saving: `df.to_csv(index=False)`, and so on.

## First look at any dataset (always do this!)
| Method | Shows |
|--------|-------|
| `df.head()`, `df.tail()`, `df.sample(5)` | rows |
| `df.shape` | (rows, cols) |
| `df.info()` | types, non-null counts, memory |
| `df.describe()` | statistics for each numeric column |
| `df.dtypes`, `df.columns` | the schema |
| `df["col"].value_counts()` | category frequencies |
| `df.isna().sum()` | missing values |
| `df.nunique()` | unique values per column |

## Adding and removing columns
`df["new"] = ...`, `df.assign(...)`, `df.drop(columns=[...])`, `df.rename(columns={...})`

## Examples

### Example 1: Series and DataFrames  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: Exploring a real dataset  ([`example_2.py`](example_2.py))

```python
import pandas as pd
from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)
df = wine.frame
print(df.shape)
print(df.head(3).iloc[:, :6])
df.info(memory_usage="deep")
print(df.describe().T.head(6).round(2))
print("target counts:\n", df["target"].value_counts())
print("missing values:", int(df.isna().sum().sum()), "| unique per column:", df.nunique().head(4).to_dict())
```

### Example 3: Reading and writing files  ([`example_3.py`](example_3.py))

```python
import pandas as pd
import io, os

csv_text = """date,city,load_mw,temp_c
2026-11-01,Kurukshetra,312,24
2026-11-02,Kurukshetra,298,22
2026-11-01,Delhi,6120,26
2026-11-02,Delhi,5980,25
"""
df = pd.read_csv(io.StringIO(csv_text), parse_dates=["date"])
print(df, df.dtypes, sep="\n")
df.to_csv("load.csv", index=False)
df.to_json("load.json", orient="records", date_format="iso")
print("CSV round trip equal:", pd.read_csv("load.csv", parse_dates=["date"]).equals(df))
print(open("load.json").read()[:120], "...")
os.remove("load.csv"); os.remove("load.json")
```

## Practice

1. Load `load_breast_cancer(as_frame=True)` and print the class balance as percentages.
2. Add a BMI column calculated from height and weight columns.
3. Save a DataFrame to Excel (`pip install openpyxl`) and read it back.

---

[⬅ Day 006](../Day-006-NumPy-Linear-Algebra-and-Random-Numbers/README.md) · [🏠 Home](../README.md) · [Day 008 ➡](../Day-008-Pandas-Selection-Filtering-and-Sorting/README.md)
