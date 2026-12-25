# Day 076 · Text Vectorization: Bag of Words, TF-IDF and Word Embeddings — N-grams catch negation
# Run: python example_2.py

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
