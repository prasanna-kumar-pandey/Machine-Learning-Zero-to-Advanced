# Day 077 · Text Classification and Sentiment Analysis

_Special Topics_

## The classic pipeline
`raw text → clean → TF-IDF (1–2 grams) → Logistic Regression / Linear SVM / Naive Bayes`
This is fast, interpretable and strong. Always try it first!

## Sentiment analysis approaches
| Approach | Example |
|----------|---------|
| Lexicon/rule-based | VADER (counts positive and negative words, handles "not" and "very") |
| Classic ML | TF-IDF + logistic regression |
| Deep learning | LSTM/CNN over embeddings |
| **Transformers** | fine-tuned BERT/RoBERTa (the best accuracy) |

## Interpreting the model
With linear models, the **largest coefficients** show which words push towards each class.

## Common tasks
Spam detection, sentiment, topic labelling, intent detection (chatbots), toxicity, routing support tickets, fake news.

## Examples

### Example 1: A TF-IDF + logistic regression sentiment classifier  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

pos = ["amazing course loved every lecture", "great explanation very clear", "excellent examples and projects", "best teacher ever",
       "very helpful and easy to follow", "loved the practical projects", "clear notes great pace", "awesome content highly recommend",
       "fantastic and well structured", "really enjoyed learning here"]
neg = ["boring and too slow", "confusing explanation not clear", "worst course waste of time", "too many errors in code",
       "not helpful at all", "poor audio and bad slides", "hard to follow and messy", "did not like the teaching",
       "terrible pace very confusing", "bad examples not recommended"]
X, y = pos + neg, [1] * 10 + [0] * 10
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=5))
print("CV accuracy:", cross_val_score(model, X, y, cv=5).mean().round(3))
model.fit(X, y)
for review in ["the projects were great and clear", "slow and confusing lectures", "not bad, quite helpful"]:
    print(f"{review!r:40} -> positive probability {model.predict_proba([review])[0, 1]:.2f}")
vec, clf = model[0], model[1]
words = np.array(vec.get_feature_names_out()); order = np.argsort(clf.coef_[0])
print("most negative words:", words[order[:5]].tolist()); print("most positive words:", words[order[-5:]].tolist())
```

### Example 2: A rule-based sentiment analyser (how VADER works)  ([`example_2.py`](example_2.py))

```python
LEXICON = {"good": 2, "great": 3, "excellent": 3, "love": 3, "happy": 2, "bad": -2, "terrible": -3, "hate": -3, "slow": -1, "boring": -2}
BOOST = {"very": 1.5, "really": 1.4, "extremely": 1.8, "slightly": 0.6}
NEGATE = {"not", "never", "no", "isn't", "don't"}

def sentiment(text):
    words = text.lower().replace(",", " ").split()
    score = 0.0
    for i, w in enumerate(words):
        if w in LEXICON:
            s = LEXICON[w]
            if i > 0 and words[i - 1] in BOOST:
                s *= BOOST[words[i - 1]]
            if any(x in NEGATE for x in words[max(0, i - 3):i]):
                s *= -0.7
            score += s
    return round(score, 2), "positive" if score > 0.5 else "negative" if score < -0.5 else "neutral"

for t in ["The course is very good", "not good at all", "really terrible and slow", "I don't hate it", "it is a course"]:
    print(f"{t:<26} -> {sentiment(t)}")
```

### Example 3: Multi-class ticket routing with LinearSVC  ([`example_3.py`](example_3.py))

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

tickets = {
    "billing": ["charged twice for bill", "refund my payment", "invoice amount wrong", "bill too high this month", "payment failed but money deducted",
                "need gst invoice", "wrong tariff applied on bill", "how to pay bill online"],
    "outage": ["no power since morning", "electricity gone in my area", "frequent power cuts", "transformer burst near house", "voltage fluctuation damaging tv",
               "power outage in sector 5", "line down after storm", "street has no electricity"],
    "connection": ["apply for new connection", "shift meter to new address", "increase sanctioned load", "change name on connection",
                   "new solar net metering", "disconnect my meter", "temporary connection for wedding", "meter installation request"],
}
X = [t for v in tickets.values() for t in v]; y = [k for k, v in tickets.items() for _ in v]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC()).fit(X_tr, y_tr)
print(classification_report(y_te, model.predict(X_te), zero_division=0))
print(model.predict(["my bill shows double amount", "no electricity after the storm", "want a solar connection"]).tolist())
```

## Practice

1. Collect 100 real product reviews and train the TF-IDF classifier on them.
2. Compare MultinomialNB, LogisticRegression and LinearSVC on the ticket data.
3. Use `pip install vaderSentiment` and compare it with your trained model.

---

[⬅ Day 076](../Day-076-Text-Vectorization-Bag-of-Words-TF-IDF-and-Word-Embeddings/README.md) · [🏠 Home](../README.md) · [Day 078 ➡](../Day-078-Machine-Learning-on-Images-Pixels-and-Features/README.md)
