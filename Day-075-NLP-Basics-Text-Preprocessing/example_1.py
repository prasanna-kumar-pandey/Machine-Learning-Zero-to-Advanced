# Day 075 · NLP Basics: Text Preprocessing — A text-cleaning pipeline with regex
# Run: python example_1.py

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
