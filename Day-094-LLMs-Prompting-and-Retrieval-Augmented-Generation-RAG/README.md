# Day 094 · LLMs, Prompting and Retrieval-Augmented Generation (RAG)

_Deep Learning_

## Large Language Models
Decoder-only transformers trained to **predict the next token** on trillions of tokens, then refined with **instruction tuning** and **RLHF**. Examples: GPT, Claude, Llama, Gemini, Mistral.

| Concept | Meaning |
|---------|---------|
| Token | a piece of a word (≈ 0.75 words in English) |
| Context window | how many tokens the model can see at once |
| Temperature | randomness of the output (0 = deterministic) |
| Top-k / top-p | sampling only from the most likely tokens |
| Embeddings | vectors for semantic search |
| Fine-tuning / LoRA | adapting a model cheaply |
| Hallucination | confident but wrong output |

## Prompting techniques
Clear instructions, examples (few-shot), asking for step-by-step reasoning, structured output (JSON), giving the model a role.

## RAG: Retrieval-Augmented Generation
1. Split your documents into chunks → 2. embed them → 3. store them in a vector database (FAISS, Chroma, pgvector) → 4. embed the user's question → 5. retrieve the top-k chunks → 6. give the chunks plus the question to the LLM.

This **grounds the answer in your own data** and reduces hallucination. It's the most common LLM application pattern.

## Agents
LLMs that **call tools** (search, code, APIs) in a loop to finish multi-step tasks.

## Examples

### Example 1: How a language model generates: a bigram model with temperature  ([`example_1.py`](example_1.py))

```python
import numpy as np
from collections import Counter, defaultdict

text = ("the grid supplies power . the solar panel supplies power to the grid . the battery stores power . "
        "the inverter converts power . the grid needs stable power . the battery supplies the grid at night .").split()
counts = defaultdict(Counter)
for a, b in zip(text, text[1:]):
    counts[a][b] += 1
rng = np.random.default_rng(0)

def generate(start, n=12, temperature=1.0):
    out = [start]
    for _ in range(n):
        nxt = counts[out[-1]]
        words, c = list(nxt), np.array(list(nxt.values()), dtype=float)
        logits = np.log(c) / temperature
        p = np.exp(logits - logits.max()); p /= p.sum()
        out.append(rng.choice(words, p=p))
    return " ".join(out)

print("P(next | 'the'):", {w: round(c / sum(counts['the'].values()), 2) for w, c in counts["the"].most_common()})
for temp in [0.1, 1.0, 3.0]:
    print(f"temperature {temp}: {generate('the', temperature=temp)}")
```

### Example 2: Building a mini RAG pipeline (retrieval + prompt)  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Chunking, similarity search and a tiny vector store  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

class TinyVectorStore:
    def __init__(self, dim=2 ** 12):
        self.vec = HashingVectorizer(n_features=dim, alternate_sign=False, norm="l2", ngram_range=(1, 2))
        self.texts, self.meta, self.matrix = [], [], None
    def add(self, texts, meta):
        X = self.vec.transform(texts).toarray()
        self.matrix = X if self.matrix is None else np.vstack([self.matrix, X])
        self.texts += texts; self.meta += meta
    def search(self, query, k=3):
        s = self.matrix @ self.vec.transform([query]).toarray().ravel()
        return [(round(float(s[i]), 3), self.meta[i], self.texts[i][:60]) for i in np.argsort(s)[::-1][:k]]

def chunk(text, size=12, overlap=4):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), size - overlap)]

doc = ("Day 66 covers PCA which reduces dimensions by projecting data on directions of maximum variance. "
       "Day 62 covers K-Means clustering which groups points around centroids. Day 85 covers dropout and batch "
       "normalization to regularize neural networks. Day 90 explains attention and transformers used in LLMs.")
store = TinyVectorStore()
pieces = chunk(doc)
store.add(pieces, [f"chunk {i}" for i in range(len(pieces))])
print(f"{len(pieces)} chunks stored (with overlap so no sentence gets cut off completely)")
for q in ["how do transformers work", "reduce dimensions of data"]:
    print(f"\nquery: {q}")
    for hit in store.search(q, 2):
        print("  ", hit)
```

## Practice

1. Build a RAG chatbot over this course's README files using sentence-transformers + FAISS + an LLM API.
2. Compare the retrieval quality of TF-IDF and dense embeddings on 20 questions you write.
3. Write 3 prompts for the same task (zero-shot, few-shot, step-by-step) and compare the outputs.

---

[⬅ Day 093](../Day-093-Generative-Models-GANs-and-Diffusion-Briefly/README.md) · [🏠 Home](../README.md) · [Day 095 ➡](../Day-095-Saving-Loading-and-Versioning-Models/README.md)
