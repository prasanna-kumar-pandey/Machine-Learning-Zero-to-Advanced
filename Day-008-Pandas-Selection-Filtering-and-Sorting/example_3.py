# Day 008 · Pandas Selection, Filtering and Sorting — String and isin filters
# Run: python example_3.py

import pandas as pd

emails = pd.DataFrame({"sender": ["boss@company.com", "win@lottery.biz", "mom@gmail.com", "offers@shop.biz"],
                       "subject": ["Project review", "YOU WON ₹10,00,000", "Dinner?", "Flat 90% OFF"]})
emails["suspicious"] = (emails["sender"].str.endswith(".biz") |
                        emails["subject"].str.contains(r"WON|OFF|₹", regex=True))
print(emails)
print(emails[emails["sender"].str.split("@").str[1].isin(["gmail.com", "company.com"])])
print(emails["subject"].str.lower().str.len())
