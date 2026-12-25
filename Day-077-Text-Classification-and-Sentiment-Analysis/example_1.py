# Day 077 · Text Classification and Sentiment Analysis — A TF-IDF + logistic regression sentiment classifier
# Run: python example_1.py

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
