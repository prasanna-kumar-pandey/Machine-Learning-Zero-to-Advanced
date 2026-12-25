# Day 045 · Naive Bayes Classifiers — Multinomial NB for text classification
# Run: python example_2.py

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.pipeline import make_pipeline

texts = ["transformer overheating oil leak", "breaker tripped overcurrent fault", "relay maintenance scheduled",
         "oil temperature high transformer alarm", "routine inspection completed ok", "fault on feeder line trip",
         "meeting about maintenance plan", "insulation failure fault detected", "monthly report submitted ok"]
labels = ["fault", "fault", "normal", "fault", "normal", "fault", "normal", "fault", "normal"]
for clf in [MultinomialNB(alpha=1.0), BernoulliNB()]:
    model = make_pipeline(CountVectorizer(), clf).fit(texts, labels)
    tests = ["transformer oil alarm", "inspection report ok", "line trip detected"]
    print(type(clf).__name__, dict(zip(tests, model.predict(tests).tolist())))
vec, nb = model.named_steps["countvectorizer"], make_pipeline(CountVectorizer(), MultinomialNB()).fit(texts, labels)[-1]
import numpy as np
words = np.array(vec.get_feature_names_out())
print("most 'fault' words:", words[np.argsort(nb.feature_log_prob_[0] - nb.feature_log_prob_[1])[::-1][:5]].tolist())
