# Day 102 · Machine Learning Interview Questions (with Answers) — Proving key answers: accuracy vs imbalance, and linear layers collapsing
# Run: python example_2.py

import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score

y = np.r_[np.zeros(990), np.ones(10)]
pred = DummyClassifier(strategy="most_frequent").fit(np.zeros((1000, 1)), y).predict(np.zeros((1000, 1)))
print(f"Q25: 'always negative' -> accuracy {accuracy_score(y, pred):.1%} but recall {recall_score(y, pred):.0%}")

torch.manual_seed(0)
l1, l2 = torch.nn.Linear(5, 8, bias=False), torch.nn.Linear(8, 3, bias=False)
x = torch.randn(4, 5)
combined = l2.weight @ l1.weight                          # a single 5 -> 3 matrix
print("Q31: two linear layers == one linear layer:", torch.allclose(l2(l1(x)), x @ combined.T, atol=1e-6))
print("     with a ReLU in between they differ:", not torch.allclose(l2(torch.relu(l1(x))), x @ combined.T, atol=1e-6))
