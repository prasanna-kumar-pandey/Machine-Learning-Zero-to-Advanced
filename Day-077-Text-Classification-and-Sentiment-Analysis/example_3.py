# Day 077 · Text Classification and Sentiment Analysis — Multi-class ticket routing with LinearSVC
# Run: python example_3.py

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
