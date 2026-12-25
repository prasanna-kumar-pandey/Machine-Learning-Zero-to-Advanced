# Day 013 · Linear Algebra for ML: Vectors, Dot Products and Norms — Cosine similarity for "documents" and projection
# Run: python example_3.py

import numpy as np

vocab = ["python", "ml", "cricket", "data", "match"]
docs = {"ML blog":     np.array([3, 5, 0, 4, 0]),
        "Python book": np.array([6, 2, 0, 3, 0]),
        "IPL news":    np.array([0, 0, 7, 1, 5])}
q = np.array([1, 1, 0, 1, 0])                 # query: "python ml data"
for name, v in docs.items():
    sim = q @ v / (np.linalg.norm(q) * np.linalg.norm(v))
    print(f"{name:<12} similarity to the query = {sim:.3f}")
a, b = np.array([2.0, 3.0]), np.array([1.0, 0.0])
proj = (a @ b) / (b @ b) * b
print("projection of a onto the x-axis:", proj, "| leftover (orthogonal) part:", a - proj)
