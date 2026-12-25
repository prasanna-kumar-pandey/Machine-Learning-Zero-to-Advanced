# Day 042 · Classification Metrics: Confusion Matrix, Precision, Recall and F1 — A multiclass classification report and confusion matrix plot
# Run: python example_3.py

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
pred = GaussianNB().fit(X_tr, y_tr).predict(X_te)
print(classification_report(y_te, pred, digits=3))
ConfusionMatrixDisplay.from_predictions(y_te, pred, cmap="Blues")
plt.title("Which digits get confused with which?")
plt.show()
