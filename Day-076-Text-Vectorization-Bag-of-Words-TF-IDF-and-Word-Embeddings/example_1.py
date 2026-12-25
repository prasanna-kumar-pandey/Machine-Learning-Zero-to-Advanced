# Day 076 · Text Vectorization: Bag of Words, TF-IDF and Word Embeddings — Bag of Words and TF-IDF by hand and with sklearn
# Run: python example_1.py

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

docs = ["the transformer is hot", "the transformer is cool", "the solar panel is hot"]
cv = CountVectorizer()
bow = cv.fit_transform(docs).toarray()
print(pd.DataFrame(bow, columns=cv.get_feature_names_out()))
N = len(docs); df = (bow > 0).sum(0)
idf = np.log((1 + N) / (1 + df)) + 1                          # sklearn's smoothed idf
tfidf = bow * idf; tfidf = tfidf / np.linalg.norm(tfidf, axis=1, keepdims=True)
print("manual TF-IDF equals sklearn:", np.allclose(tfidf, TfidfVectorizer().fit_transform(docs).toarray()))
print(pd.DataFrame(tfidf, columns=cv.get_feature_names_out()).round(2))
print("'the' and 'is' appear everywhere, so they get the lowest weights")
