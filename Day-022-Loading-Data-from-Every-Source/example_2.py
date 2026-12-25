# Day 022 · Loading Data from Every Source — Nested JSON from an API and SQL
# Run: python example_2.py

import json
import sqlite3
import pandas as pd

api_response = json.loads("""[
 {"id": 1, "name": "Asha", "address": {"city": "Delhi", "pin": "110001"}, "orders": [{"amt": 500}, {"amt": 200}]},
 {"id": 2, "name": "Ravi", "address": {"city": "Kurukshetra", "pin": "136119"}, "orders": [{"amt": 999}]}
]""")
users = pd.json_normalize(api_response, sep="_")
orders = pd.json_normalize(api_response, record_path="orders", meta=["id", "name"])
print(users.drop(columns="orders"), orders, sep="\n\n")

con = sqlite3.connect(":memory:")
orders.to_sql("orders", con, index=False)
print("\nfrom SQL:\n", pd.read_sql("SELECT name, SUM(amt) AS total FROM orders GROUP BY name", con))
