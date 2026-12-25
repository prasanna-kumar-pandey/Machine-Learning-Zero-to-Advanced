# Day 094 · LLMs, Prompting and Retrieval-Augmented Generation (RAG) — Building a mini RAG pipeline (retrieval + prompt)
# Run: python example_2.py

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

knowledge = """Net metering lets consumers with rooftop solar export surplus energy to the grid and get credit on their bill.
To apply for net metering, submit the application form, the solar installer certificate and an ID proof at the DISCOM office.
A transformer oil temperature above 90 degrees Celsius triggers an alarm and the load must be reduced.
Bills can be paid online using UPI, net banking or debit card through the official portal.
A new domestic connection needs an address proof, an ID proof and a load declaration form.
Frequent tripping of a breaker is usually caused by overload, a short circuit or a ground fault."""
chunks = [s.strip() for s in knowledge.split("\n")]
vec = TfidfVectorizer(stop_words="english").fit(chunks)
index = vec.transform(chunks)

def retrieve(question, k=2):
    scores = (index @ vec.transform([question]).T).toarray().ravel()
    return [chunks[i] for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]

question = "What documents do I need for net metering?"
context = retrieve(question)
prompt = ("You are a helpful electricity-utility assistant. Answer ONLY using the context. "
          "If the answer is not in the context, say you don't know.\n\n"
          + "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context)) + f"\n\nQuestion: {question}\nAnswer:")
print(prompt)
print("\n-> Send this prompt to any LLM API (Claude, GPT, a local Llama) to get a grounded answer.")
