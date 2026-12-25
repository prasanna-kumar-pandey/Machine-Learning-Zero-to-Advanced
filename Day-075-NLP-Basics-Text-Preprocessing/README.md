# Day 075 · NLP Basics: Text Preprocessing

_Special Topics_

## The text-cleaning pipeline
1. **Lowercase**.
2. Remove noise: HTML, URLs, emails, emojis (or keep them as features!), numbers, punctuation.
3. **Tokenise**: split into words or subwords.
4. Remove **stopwords** ("the", "is", "and"). ⚠️ Not for sentiment, where "not" matters!
5. Normalise:
   - **Stemming**: chop off endings ("running" → "run", "studies" → "studi"). Fast but crude.
   - **Lemmatization**: the dictionary form ("better" → "good", "studies" → "study"). Accurate.
6. Handle negation, spelling mistakes, slang and Hinglish.

## Libraries
| Library | Strength |
|---------|----------|
| `re`, `str` | basics |
| **NLTK** | classic toolkit (stemmers, stopwords, tokenisers) |
| **spaCy** | fast industrial NLP (lemmas, POS tags, named entities) |
| Hugging Face `tokenizers` | subword tokenisation (BPE, WordPiece) for transformers |

Modern transformers need **little** cleaning, because their tokenisers handle raw text.

## Examples

### Example 1: A text-cleaning pipeline with regex  ([`example_1.py`](example_1.py))

```python
import re
from collections import Counter

STOP = set("a an the is are was were to of and or in on for with this that it be at by from as i you we they".split())
raw = """<p>WOW!!! Check https://example.com for the BEST Python course 😀. Email me at prasanna@mail.com.
Learning ML in 2026 is AMAZING, but the maths isn't easy... #MachineLearning</p>"""

def clean(text, remove_stop=True):
    text = re.sub(r"<[^>]+>", " ", text)                      # HTML tags
    text = re.sub(r"https?://\S+|\S+@\S+", " ", text)          # URLs and emails
    text = re.sub(r"#(\w+)", r"\1", text)                     # keep the hashtag word
    text = text.lower()
    text = re.sub(r"n't", " not", text)                       # expand the negation
    tokens = re.findall(r"[a-z]+", text)
    return [t for t in tokens if not (remove_stop and t in STOP)]

tokens = clean(raw)
print(tokens)
print("most common:", Counter(tokens).most_common(3))
```

### Example 2: Stemming vs lemmatization  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Tokenisation levels: words, n-grams, characters and subwords  ([`example_3.py`](example_3.py))

```python
import re
from collections import Counter

text = "machine learning makes machines learn from data"
words = text.split()
print("word tokens:", words)
print("bigrams    :", list(zip(words, words[1:]))[:4])
print("char 3-grams of 'learning':", [text[11 + i: 14 + i] for i in range(6)])

corpus = ["low", "lower", "lowest", "newer", "wider", "new"] * 5
vocab = Counter(" ".join(w) + " </w>" for w in corpus)
for step in range(5):                                         # byte-pair encoding: merge the most frequent pair
    pairs = Counter()
    for word, freq in vocab.items():
        sym = word.split()
        for a, b in zip(sym, sym[1:]):
            pairs[(a, b)] += freq
    best = max(pairs, key=pairs.get)
    vocab = Counter({re.sub(rf"(?<!\S){re.escape(best[0])} {re.escape(best[1])}(?!\S)", "".join(best), w): f for w, f in vocab.items()})
    print(f"BPE merge {step + 1}: {best} -> {''.join(best)}")
print("subword vocabulary:", sorted({s for w in vocab for s in w.split()}))
```

## Practice

1. Write a cleaner for Hinglish text (map "nhi", "nahi" and "nahin" to "not").
2. Count the 20 most frequent words in a book, with and without stopwords.
3. Install spaCy and extract the named entities from a news paragraph.

---

[⬅ Day 074](../Day-074-Recommender-Systems/README.md) · [🏠 Home](../README.md) · [Day 076 ➡](../Day-076-Text-Vectorization-Bag-of-Words-TF-IDF-and-Word-Embeddings/README.md)
