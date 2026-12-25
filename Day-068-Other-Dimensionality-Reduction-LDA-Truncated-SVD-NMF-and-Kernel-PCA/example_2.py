# Day 068 · Other Dimensionality Reduction: LDA, Truncated SVD, NMF and Kernel PCA — NMF topics and Truncated SVD (LSA) on text
# Run: python example_2.py

import numpy as np
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

docs = ["transformer oil temperature fault", "breaker relay protection fault trip", "solar panel inverter power output",
        "battery storage microgrid solar", "cricket match score wicket", "batsman scored century in match",
        "inverter grid solar energy", "relay fault protection scheme", "team won the cricket series"]
vec = TfidfVectorizer(); X = vec.fit_transform(docs)
words = np.array(vec.get_feature_names_out())
nmf = NMF(n_components=3, random_state=0, max_iter=1000).fit(X)
for i, comp in enumerate(nmf.components_):
    print(f"NMF topic {i}:", words[np.argsort(comp)[::-1][:4]].tolist())
lsa = TruncatedSVD(2, random_state=0).fit(X)
print("LSA explained variance:", lsa.explained_variance_ratio_.round(3), "| works directly on the sparse matrix:", X.format)
