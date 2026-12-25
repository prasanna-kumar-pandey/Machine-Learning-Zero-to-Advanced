# Day 076 · Text Vectorization: Bag of Words, TF-IDF and Word Embeddings

_Special Topics_

## Turning text into numbers
| Method | Idea | Notes |
|--------|------|-------|
| **Bag of Words (CountVectorizer)** | count how many times each word appears | ignores word order; sparse |
| **N-grams** | also count word pairs and triples ("not good") | captures some order |
| **TF-IDF** | TF × log(N / DF): rare, distinctive words weigh more | a strong classic baseline |
| Hashing vectorizer | hash words into a fixed number of buckets | memory-efficient, for streaming |
| **Word embeddings** (Word2Vec, GloVe, FastText) | dense vectors where similar words are close | "king − man + woman ≈ queen" |
| **Contextual embeddings** (BERT, sentence-transformers) | a word's vector depends on its sentence | the state of the art |

## Useful CountVectorizer / TfidfVectorizer settings
`ngram_range=(1, 2)`, `min_df`, `max_df`, `max_features`, `stop_words`, `sublinear_tf=True`, `analyzer="char_wb"`

## Examples

### Example 1: Bag of Words and TF-IDF by hand and with sklearn  ([`example_1.py`](example_1.py))

```python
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
```

### Example 2: N-grams catch negation  ([`example_2.py`](example_2.py))

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

train = ["good product", "very good", "good value", "really good", "bad quality", "really bad", "very bad", "bad product",
         "not good", "not good at all", "not bad", "not bad at all", "honestly not bad", "not good value"]
labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0]
test = ["not good quality", "not bad value"]          # unseen phrases
for ngram in [(1, 1), (1, 2)]:
    vec = CountVectorizer(ngram_range=ngram)
    clf = LogisticRegression(C=10).fit(vec.fit_transform(train), labels)
    print(f"ngram_range={ngram}: predictions for {test} = {clf.predict(vec.transform(test)).tolist()}  (the truth is [0, 1])")
print("bigram features:", [f for f in vec.get_feature_names_out() if " " in f])
```

### Example 3: Word2Vec-style embeddings from co-occurrence with SVD  ([`example_3.py`](example_3.py))

```python
import numpy as np
from collections import Counter

corpus = ("the king rules the kingdom . the queen rules the kingdom . the man works in the field . "
          "the woman works in the field . the king is a man . the queen is a woman . "
          "the prince is a young man . the princess is a young woman .").split()
vocab = sorted(set(corpus)); ix = {w: i for i, w in enumerate(vocab)}
C = np.zeros((len(vocab), len(vocab)))
for i, w in enumerate(corpus):
    for j in range(max(0, i - 2), min(len(corpus), i + 3)):
        if i != j:
            C[ix[w], ix[corpus[j]]] += 1
ppmi = np.maximum(np.log((C * C.sum()) / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True)) + 1e-12), 0)   # positive PMI
U, S, _ = np.linalg.svd(ppmi)
emb = U[:, :6] * S[:6]
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
sim = lambda a, b: float(emb[ix[a]] @ emb[ix[b]])
for a, b in [("king", "queen"), ("man", "woman"), ("king", "field"), ("prince", "princess")]:
    print(f"similarity({a}, {b}) = {sim(a, b):+.2f}")
print("Words used in identical contexts get (almost) identical vectors: that's the distributional hypothesis.")
print("For real embeddings: gensim Word2Vec, or sentence-transformers (pip install sentence-transformers)")
```

## Practice

1. Compare `min_df=2` with `min_df=1` on a real corpus: how many features does each give?
2. Use character n-grams (`analyzer="char_wb"`) to classify text that has typos.
3. Find the 5 nearest words to "king" in the toy embedding space.

---

[⬅ Day 075](../Day-075-NLP-Basics-Text-Preprocessing/README.md) · [🏠 Home](../README.md) · [Day 077 ➡](../Day-077-Text-Classification-and-Sentiment-Analysis/README.md)
