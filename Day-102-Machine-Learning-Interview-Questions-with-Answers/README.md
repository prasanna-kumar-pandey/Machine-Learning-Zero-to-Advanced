# Day 102 · Machine Learning Interview Questions (with Answers)

_MLOps and Career_

## 50 must-know questions
**Fundamentals**
1. **Supervised vs unsupervised?** Labels vs no labels.
2. **Bias vs variance?** Underfitting vs overfitting. The total error is bias² + variance + noise.
3. **How do you detect overfitting?** A big gap between train and validation scores, or learning curves.
4. **How do you prevent it?** More data, regularisation, a simpler model, CV, early stopping, dropout, ensembles.
5. **Parameters vs hyperparameters?** Learned vs set by you.
6. **Why split train, validation and test?** Learn, tune, then get a final unbiased estimate.
7. **What's cross-validation?** Train and validate on k different splits, then average.
8. **What's data leakage?** Information from the test set or the future reaching training. Fix it with pipelines and correct splits.
9. **What's the curse of dimensionality?** In high dimensions, data becomes sparse and distances become meaningless.
10. **Generative vs discriminative?** Models P(x, y) (Naive Bayes) vs models P(y | x) (logistic regression).

**Algorithms**
11. **Linear regression assumptions?** Linearity, independence, normal residuals, equal variance, no multicollinearity.
12. **Why not use MSE for logistic regression?** It's non-convex there. Log loss is convex.
13. **L1 vs L2?** L1 gives sparse weights (feature selection). L2 shrinks every weight smoothly.
14. **How does KNN work, and what are its downsides?** Distance-based voting. Slow to predict, needs scaling, suffers from the curse of dimensionality.
15. **What's naive about Naive Bayes?** It assumes the features are independent given the class.
16. **SVM kernel trick?** It computes inner products in a high-dimensional space implicitly.
17. **Gini vs entropy?** Both measure impurity. Gini is faster to compute, and the results are usually similar.
18. **Bagging vs boosting?** Parallel models that reduce variance vs sequential models that reduce bias.
19. **Why do Random Forests work?** They average de-correlated trees (bootstrap samples + random features).
20. **XGBoost vs Random Forest?** Boosting is usually more accurate but needs more tuning. A Random Forest is robust with its defaults.
21. **How does K-Means work? How do you choose k?** Assign points, update centroids. Use the elbow method or the silhouette score.
22. **PCA in one line?** Project the data onto the orthogonal directions of maximum variance (the covariance eigenvectors).
23. **DBSCAN vs K-Means?** Any cluster shape, finds noise, no k needed vs spherical clusters with a given k.

**Evaluation**
24. **Precision vs recall?** Of the predicted positives, how many are correct vs of the actual positives, how many were found.
25. **When is accuracy misleading?** On imbalanced data.
26. **What's ROC-AUC?** The probability that a random positive is ranked above a random negative.
27. **ROC vs PR curve?** Use PR for heavily imbalanced data.
28. **Regression metrics?** MAE, RMSE, R², MAPE.
29. **How do you handle imbalanced data?** Class weights, resampling/SMOTE, thresholds, the right metrics.
30. **What's calibration?** Whether predicted probabilities match observed frequencies.

**Deep learning**
31. **Why use non-linear activations?** Without them, stacked layers collapse into one linear model.
32. **What's backpropagation?** The chain rule applied from the output back through the layers.
33. **Vanishing gradients and their fixes?** ReLU, good initialisation, batch norm, residual connections, LSTMs.
34. **What's dropout?** Randomly zeroing neurons during training. It regularises the network.
35. **Batch norm?** Normalises the inputs of each layer, giving faster and more stable training.
36. **Adam vs SGD?** Adam adapts the learning rate per parameter. SGD with momentum sometimes generalises better.
37. **What's a CNN good at, and why?** Images: local patterns, weight sharing, translation equivariance.
38. **RNN vs LSTM?** The LSTM's gates fix the vanishing-gradient problem and give it long-term memory.
39. **What's attention?** A weighted sum of values, where the weights come from query-key similarity.
40. **Why did transformers replace RNNs?** They process sequences in parallel and capture long-range dependencies.
41. **What's transfer learning?** Reusing a pretrained model's features. Great when you have little data.
42. **What's RAG?** Retrieve relevant documents, then generate an answer from them, which grounds the LLM.

**Practical**
43. **How do you handle missing data?** Drop, impute (median, KNN, iterative), add an indicator, or use models that handle NaN.
44. **How do you encode a feature with 10,000 categories?** Target or frequency encoding, hashing, or embeddings.
45. **Feature scaling: when is it needed?** For distance-based models, gradient descent, regularised models and PCA. Not for trees.
46. **How do you choose a model?** Baseline → simple → complex, compared with CV on the business metric.
47. **What is model drift?** Data or concept changes in production. Monitor it with PSI and track performance.
48. **How do you explain a model?** Feature importance, PDPs, SHAP, LIME.
49. **The model is 99% accurate but the business is unhappy. Why?** Imbalance, the wrong metric, leakage, or drift.
50. **Walk me through an ML project.** Problem → data → EDA → features → model → evaluation → deployment → monitoring.

## Examples

### Example 1: Proving key answers: bias-variance, L1 vs L2, bagging vs boosting  ([`example_1.py`](example_1.py))

```python
import numpy as np
from sklearn.datasets import make_regression, make_classification
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y, coef = make_regression(n_samples=200, n_features=30, n_informative=5, noise=10, coef=True, random_state=0)
print("Q13 L1 vs L2: zero coefficients -> Lasso:", int((Lasso(alpha=1).fit(X, y).coef_ == 0).sum()), "| Ridge:", int((Ridge(alpha=1).fit(X, y).coef_ == 0).sum()), "(true zeros: 25)")
Xc, yc = make_classification(n_samples=1500, n_features=20, n_informative=6, flip_y=0.05, random_state=0)
for name, m in [("single deep tree (high variance)", DecisionTreeClassifier(random_state=0)), ("stump (high bias)", DecisionTreeClassifier(max_depth=1)),
                ("bagging -> Random Forest", RandomForestClassifier(random_state=0)), ("boosting -> GBM", GradientBoostingClassifier(random_state=0))]:
    print(f"Q2/Q18 {name:<33} CV accuracy = {cross_val_score(m, Xc, yc, cv=5).mean():.3f}")
```

### Example 2: Proving key answers: accuracy vs imbalance, and linear layers collapsing  ([`example_2.py`](example_2.py))

```python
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
```

### Example 3: Proving key answers: leakage, scaling and the curse of dimensionality  ([`example_3.py`](example_3.py))

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
Xn, yn = rng.normal(size=(80, 3000)), rng.integers(0, 2, 80)
leak = cross_val_score(LogisticRegression(), SelectKBest(f_classif, k=10).fit_transform(Xn, yn), yn, cv=5).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=10), LogisticRegression()), Xn, yn, cv=5).mean()
print(f"Q8 leakage on pure noise: leaky CV={leak:.2f} vs honest CV={honest:.2f} (the truth is 0.5)")
Xw, yw = load_wine(return_X_y=True)
print(f"Q45 KNN on wine: unscaled={cross_val_score(KNeighborsClassifier(), Xw, yw, cv=5).mean():.3f} vs scaled={cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier()), Xw, yw, cv=5).mean():.3f}")
for d in [2, 50, 1000]:
    P = rng.random((300, d)); dist = np.linalg.norm(P[1:] - P[0], axis=1)
    print(f"Q9 d={d:<5} nearest/farthest distance ratio = {dist.min() / dist.max():.2f}")
```

## Practice

1. Answer all 50 questions out loud in under 60 seconds each.
2. Pick 5 answers and write code that proves each one (like the examples).
3. Do a mock interview: explain one of your projects end to end in 5 minutes.

---

[⬅ Day 101](../Day-101-How-to-Approach-Any-ML-Problem-The-Complete-Checklist/README.md) · [🏠 Home](../README.md) · [Day 103 ➡](../Day-103-Common-Machine-Learning-Mistakes-and-How-to-Avoid-Them/README.md)
