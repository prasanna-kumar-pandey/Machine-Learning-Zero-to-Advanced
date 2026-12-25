# Day 026 · Encoding Categorical Variables — Label, ordinal and one-hot encoding
# Run: python example_1.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, OneHotEncoder

df = pd.DataFrame({"city": ["Delhi", "Pune", "Delhi", "Kurukshetra"],
                   "size": ["small", "large", "medium", "small"],
                   "label": ["yes", "no", "yes", "no"]})
print("label encoder (target):", LabelEncoder().fit_transform(df["label"]))
ordinal = OrdinalEncoder(categories=[["small", "medium", "large"]])
print("ordinal size:", ordinal.fit_transform(df[["size"]]).ravel())
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
print(pd.DataFrame(ohe.fit_transform(df[["city"]]), columns=ohe.get_feature_names_out()))
print("unseen city 'Agra' ->", ohe.transform(pd.DataFrame({"city": ["Agra"]})))
print(pd.get_dummies(df, columns=["city"], drop_first=True, dtype=int))
