# Day 080 · Online and Incremental Learning — Streaming text with HashingVectorizer and drift detection
# Run: python example_3.py

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

vec = HashingVectorizer(n_features=2 ** 16, alternate_sign=False)
clf = SGDClassifier(loss="log_loss", random_state=0)
rng = np.random.default_rng(0)
spam_words = ["win", "free", "prize", "offer", "click"]; ham_words = ["meeting", "notes", "lab", "project", "exam"]
new_spam = ["crypto", "airdrop", "wallet", "bonus", "token"]
errors = []
for t in range(40):
    spam_vocab = spam_words if t < 20 else new_spam           # spammers change tactics at t = 20
    labels = rng.integers(0, 2, 50)
    texts = [" ".join(rng.choice(spam_vocab if lab else ham_words, 4)) for lab in labels]
    Xb = vec.transform(texts)
    if t > 0:
        err = 1 - clf.score(Xb, labels); errors.append(err)
        if len(errors) > 3 and err > 2 * np.mean(errors[-4:-1]) + 0.05:
            print(f"⚠️ drift detected at batch {t}: error jumped to {err:.2f}")
    clf.partial_fit(Xb, labels, classes=[0, 1])
print("error rate in the last 5 batches (after adapting):", np.round(errors[-5:], 2))
