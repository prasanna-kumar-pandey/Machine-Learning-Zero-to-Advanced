# Day 007 · Pandas Series and DataFrame Basics — Reading and writing files
# Run: python example_3.py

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
