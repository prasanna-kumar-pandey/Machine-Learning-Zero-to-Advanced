# Day 004 · NumPy Indexing, Slicing and Boolean Masks — Boolean masks for filtering data
# Run: python example_2.py

import numpy as np

rng = np.random.default_rng(1)
marks = rng.integers(20, 100, size=10)
names = np.array(list("ABCDEFGHIJ"))
print("marks:", marks)
print("passed:", names[marks >= 40])
print("distinction:", names[(marks >= 75) & (marks < 100)])
print("count failed:", np.sum(marks < 40), "| percent passed:", np.mean(marks >= 40) * 100)
print("grade:", np.where(marks >= 75, "A", np.where(marks >= 40, "P", "F")))
marks[marks < 40] = 40                       # grace marks using a mask
print("after grace:", marks, "| clipped:", np.clip(marks, 50, 90))
