# Day 009 · Pandas GroupBy, Aggregation, Pivot and Merge — Pivot tables, crosstab and melt
# Run: python example_2.py

import pandas as pd

sales = pd.DataFrame({"month": ["Jan", "Jan", "Feb", "Feb", "Feb", "Mar"],
                      "region": ["North", "South", "North", "South", "North", "South"],
                      "units": [120, 90, 150, 110, 30, 95]})
pivot = sales.pivot_table(index="region", columns="month", values="units", aggfunc="sum", fill_value=0)
print(pivot[["Jan", "Feb", "Mar"]])
print(pd.crosstab(sales["region"], sales["month"], margins=True))
long = pivot.reset_index().melt(id_vars="region", var_name="month", value_name="units")
print(long.head())
