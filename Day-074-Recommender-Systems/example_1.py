# Day 074 · Recommender Systems — Content-based recommendations with TF-IDF
# Run: python example_1.py

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

courses = {
    "Python Basics": "python programming beginner variables loops functions",
    "Advanced Python": "python decorators generators asyncio metaclasses",
    "Machine Learning": "machine learning regression classification scikit python",
    "Deep Learning": "neural networks pytorch deep learning cnn rnn",
    "Power Systems": "power flow transformer generator grid protection",
    "Microgrids": "microgrid solar battery inverter grid renewable",
    "Data Science": "pandas numpy visualization statistics python data",
}
names = list(courses)
sim = cosine_similarity(TfidfVectorizer().fit_transform(courses.values()))

def recommend(title, k=3):
    i = names.index(title)
    return [(names[j], round(float(sim[i, j]), 2)) for j in np.argsort(sim[i])[::-1] if j != i][:k]

for t in ["Machine Learning", "Microgrids"]:
    print(f"liked '{t}' ->", recommend(t))
