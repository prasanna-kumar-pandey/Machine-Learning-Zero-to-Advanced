# Day 075 · NLP Basics: Text Preprocessing — Stemming vs lemmatization
# Run: python example_2.py

import re

def simple_stem(word):
    for suffix in ["ational", "ization", "ing", "edly", "ed", "ies", "es", "s", "ly"]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word

LEMMAS = {"better": "good", "ran": "run", "mice": "mouse", "studies": "study", "was": "be", "children": "child"}
words = ["running", "studies", "connected", "connection", "happily", "better", "ran", "mice", "children"]
for w in words:
    print(f"{w:<12} stem={simple_stem(w):<10} lemma={LEMMAS.get(w, simple_stem(w))}")
try:
    from nltk.stem import PorterStemmer
    ps = PorterStemmer()
    print("NLTK Porter:", [ps.stem(w) for w in words])
except ImportError:
    print("pip install nltk spacy -> real stemmers and lemmatizers")
