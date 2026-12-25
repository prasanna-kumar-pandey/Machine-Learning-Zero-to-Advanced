![Machine Learning course cover: 103 points split by an SVM boundary](images/cover.png)

# 🤖 Machine Learning: Zero to Advanced (Day-wise)

A complete **day-by-day** Machine Learning course. You start with **NumPy and the maths behind ML**, go through **every classical algorithm** (built from scratch *and* with scikit-learn), then move on to ensembles, unsupervised learning, NLP, time series, recommenders, **deep learning with PyTorch**, transformers and MLOps.

**103 days · 309 runnable code files**

## 🖼️ What you will make

These graphs come straight from the programs in this course. Click one to open its lesson.

| | | |
|:---:|:---:|:---:|
| [<img src="images/gradient-descent.png" width="260" alt="Gradient descent on the MSE bowl">](Day-035-Gradient-Descent-for-Linear-Regression-From-Scratch/README.md) | [<img src="images/digit-confusion-matrix.png" width="260" alt="Which digits get confused">](Day-042-Classification-Metrics-Confusion-Matrix-Precision-Recall-and-F1/README.md) | [<img src="images/regression-tree.png" width="260" alt="A regression tree in steps">](Day-049-Decision-Trees-Pruning-Regression-Trees-and-Visualization/README.md) |
| **Day 035**: Gradient descent on the MSE bowl | **Day 042**: Which digits get confused | **Day 049**: A regression tree in steps |
| [<img src="images/early-stopping.png" width="260" alt="When to stop training">](Day-011-Data-Visualization-with-Matplotlib/README.md) | [<img src="images/city-dendrogram.png" width="260" alt="Indian cities, clustered">](Day-063-Hierarchical-Clustering/README.md) | [<img src="images/tsne-digits.png" width="260" alt="Handwritten digits in 2-D with t-SNE">](Day-067-t-SNE-UMAP-and-Manifold-Learning/README.md) |
| **Day 011**: When to stop training | **Day 063**: Indian cities, clustered | **Day 067**: Handwritten digits in 2-D with t-SNE |

Every day folder has:

- 📖 **`README.md`**: easy notes (the idea, the intuition, the maths, when to use it, its pros and cons)
- 💻 **`example_1.py`, `example_2.py`, `example_3.py`**: runnable code. Most algorithms are written **from scratch in NumPy first**, then with **scikit-learn / PyTorch**
- 🏋️ **Practice**: exercises to test yourself
- ⬅ ➡ links to the previous and next day

## 🗺️ How to follow this course

1. You should know basic Python first. If you don't, start with [Python-Zero-to-Advanced](https://github.com/prasanna-kumar-pandey/Python-Zero-to-Advanced).
2. Set up the environment once:
   ```bash
   git clone https://github.com/prasanna-kumar-pandey/Machine-Learning-Zero-to-Advanced.git
   cd Machine-Learning-Zero-to-Advanced
   python -m venv .venv
   # Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Start at **[Day 001](Day-001-What-is-Machine-Learning/README.md)** and go in order.
4. Every day: **read** the notes → **run** the examples → **change the parameters** and watch what happens → **do** the practice questions.
   ```bash
   cd Day-001-What-is-Machine-Learning
   python example_1.py
   ```
5. The examples use **built-in or generated datasets**, so they work offline. Plots open in a window; close the window to continue.

## 🎯 Phases

| Phase | What you learn |
|-------|----------------|
| **Foundations** | What ML is, NumPy, Pandas, Matplotlib/Seaborn, linear algebra, calculus, optimisation, probability, statistics, information theory |
| **Data Preprocessing** | Loading data, EDA, missing values, outliers, encoding, scaling, transforms, feature engineering and selection, data leakage, pipelines |
| **Regression** | Linear, multiple, polynomial, gradient descent, Ridge/Lasso/ElasticNet, metrics, the bias-variance trade-off |
| **Classification** | Logistic/softmax regression, metrics, ROC/PR, KNN, Naive Bayes, SVM and kernels, decision trees, imbalanced data |
| **Ensembles & Model Selection** | Voting, bagging, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, stacking, cross-validation, tuning, interpretability |
| **Unsupervised Learning** | K-Means, hierarchical, DBSCAN, GMM, PCA, t-SNE, LDA/NMF, anomaly detection, association rules, semi-supervised |
| **Special Topics** | Time series, forecasting, recommender systems, NLP, image features, reinforcement learning, online learning |
| **Deep Learning** | Perceptron, backprop from scratch, optimisers, regularisation, PyTorch, CNN, RNN/LSTM, attention and transformers, autoencoders, GANs, LLM and RAG basics |
| **MLOps & Career** | Saving models, serving APIs, experiment tracking, drift monitoring, testing ML code, responsible AI, interview questions, common mistakes |

## 👤 Author

**Prasanna Kumar Pandey**, PhD Scholar (Electrical Engineering, Artificial Neural Networks), NIT Kurukshetra · GitHub: [@prasanna-kumar-pandey](https://github.com/prasanna-kumar-pandey) · LinkedIn: [prasanna-kumar-pandey](https://www.linkedin.com/in/prasanna-kumar-pandey)

More from me: [Python](https://github.com/prasanna-kumar-pandey/Python-Zero-to-Advanced) · [MATLAB](https://github.com/prasanna-kumar-pandey/MATLAB-Zero-to-Advanced) · [SQL](https://github.com/prasanna-kumar-pandey/SQL-Zero-to-Advanced) · [C](https://github.com/prasanna-kumar-pandey/C-Programming-Zero-to-Advanced) · [C++](https://github.com/prasanna-kumar-pandey/CPP-Zero-to-Advanced) · [Java](https://github.com/prasanna-kumar-pandey/Java-Zero-to-Advanced) · [DSA with Java](https://github.com/prasanna-kumar-pandey/DSA-with-Java) · [AgentML Studio](https://github.com/prasanna-kumar-pandey/AgentML-Studio)

If this course helps you, please ⭐ star the repo and share it!

# 📅 Day-wise Contents

## Foundations (Day 1 – Day 21)

_What ML is, the Python data stack (NumPy, Pandas, plotting) and the maths behind ML._

| Day | Topic | Files |
|-----|-------|-------|
| 001 | [What is Machine Learning?](Day-001-What-is-Machine-Learning/README.md) | 3 |
| 002 | [Setting Up Your ML Environment](Day-002-Setting-Up-Your-ML-Environment/README.md) | 3 |
| 003 | [NumPy Arrays: The Foundation of ML](Day-003-NumPy-Arrays-The-Foundation-of-ML/README.md) | 3 |
| 004 | [NumPy Indexing, Slicing and Boolean Masks](Day-004-NumPy-Indexing-Slicing-and-Boolean-Masks/README.md) | 3 |
| 005 | [NumPy Broadcasting, Vectorization and Aggregation](Day-005-NumPy-Broadcasting-Vectorization-and-Aggregation/README.md) | 3 |
| 006 | [NumPy Linear Algebra and Random Numbers](Day-006-NumPy-Linear-Algebra-and-Random-Numbers/README.md) | 3 |
| 007 | [Pandas Series and DataFrame Basics](Day-007-Pandas-Series-and-DataFrame-Basics/README.md) | 3 |
| 008 | [Pandas Selection, Filtering and Sorting](Day-008-Pandas-Selection-Filtering-and-Sorting/README.md) | 3 |
| 009 | [Pandas GroupBy, Aggregation, Pivot and Merge](Day-009-Pandas-GroupBy-Aggregation-Pivot-and-Merge/README.md) | 3 |
| 010 | [Pandas Data Cleaning: Missing Values, Types, Strings and Dates](Day-010-Pandas-Data-Cleaning-Missing-Values-Types-Strings-and-Dates/README.md) | 3 |
| 011 | [Data Visualization with Matplotlib](Day-011-Data-Visualization-with-Matplotlib/README.md) | 3 |
| 012 | [Statistical Visualization with Seaborn](Day-012-Statistical-Visualization-with-Seaborn/README.md) | 3 |
| 013 | [Linear Algebra for ML: Vectors, Dot Products and Norms](Day-013-Linear-Algebra-for-ML-Vectors-Dot-Products-and-Norms/README.md) | 3 |
| 014 | [Linear Algebra for ML: Matrices, Eigenvalues and SVD](Day-014-Linear-Algebra-for-ML-Matrices-Eigenvalues-and-SVD/README.md) | 3 |
| 015 | [Calculus for ML: Derivatives, Gradients and the Chain Rule](Day-015-Calculus-for-ML-Derivatives-Gradients-and-the-Chain-Rule/README.md) | 3 |
| 016 | [Optimization: Gradient Descent and Its Variants](Day-016-Optimization-Gradient-Descent-and-Its-Variants/README.md) | 3 |
| 017 | [Probability for ML: Rules, Conditional Probability and Bayes](Day-017-Probability-for-ML-Rules-Conditional-Probability-and-Bayes/README.md) | 3 |
| 018 | [Probability Distributions and the Central Limit Theorem](Day-018-Probability-Distributions-and-the-Central-Limit-Theorem/README.md) | 3 |
| 019 | [Descriptive Statistics, Correlation and Covariance](Day-019-Descriptive-Statistics-Correlation-and-Covariance/README.md) | 3 |
| 020 | [Inferential Statistics: Confidence Intervals and Hypothesis Testing](Day-020-Inferential-Statistics-Confidence-Intervals-and-Hypothesis-Testing/README.md) | 3 |
| 021 | [Information Theory and Maximum Likelihood](Day-021-Information-Theory-and-Maximum-Likelihood/README.md) | 3 |

## Data Preprocessing (Day 22 – Day 32)

_Turn raw, messy data into clean, well-engineered features without leaking information._

| Day | Topic | Files |
|-----|-------|-------|
| 022 | [Loading Data from Every Source](Day-022-Loading-Data-from-Every-Source/README.md) | 3 |
| 023 | [Exploratory Data Analysis (EDA) Workflow](Day-023-Exploratory-Data-Analysis-EDA-Workflow/README.md) | 3 |
| 024 | [Handling Missing Values](Day-024-Handling-Missing-Values/README.md) | 3 |
| 025 | [Outlier Detection and Treatment](Day-025-Outlier-Detection-and-Treatment/README.md) | 3 |
| 026 | [Encoding Categorical Variables](Day-026-Encoding-Categorical-Variables/README.md) | 3 |
| 027 | [Feature Scaling: Standardization and Normalization](Day-027-Feature-Scaling-Standardization-and-Normalization/README.md) | 3 |
| 028 | [Feature Transformations: Log, Box-Cox, Binning and Polynomials](Day-028-Feature-Transformations-Log-Box-Cox-Binning-and-Polynomials/README.md) | 3 |
| 029 | [Feature Engineering](Day-029-Feature-Engineering/README.md) | 3 |
| 030 | [Feature Selection](Day-030-Feature-Selection/README.md) | 3 |
| 031 | [Train/Validation/Test Splits and Data Leakage](Day-031-Train-Validation-Test-Splits-and-Data-Leakage/README.md) | 3 |
| 032 | [Scikit-learn API, Pipelines and ColumnTransformer](Day-032-Scikit-learn-API-Pipelines-and-ColumnTransformer/README.md) | 3 |

## Regression (Day 33 – Day 39)

_Predict numbers: linear models from scratch, gradient descent, regularization, metrics and the bias-variance trade-off._

| Day | Topic | Files |
|-----|-------|-------|
| 033 | [Simple Linear Regression](Day-033-Simple-Linear-Regression/README.md) | 3 |
| 034 | [Multiple Linear Regression and Its Assumptions](Day-034-Multiple-Linear-Regression-and-Its-Assumptions/README.md) | 3 |
| 035 | [Gradient Descent for Linear Regression (From Scratch)](Day-035-Gradient-Descent-for-Linear-Regression-From-Scratch/README.md) | 3 |
| 036 | [Polynomial Regression and Overfitting](Day-036-Polynomial-Regression-and-Overfitting/README.md) | 3 |
| 037 | [Regularization: Ridge, Lasso and ElasticNet](Day-037-Regularization-Ridge-Lasso-and-ElasticNet/README.md) | 3 |
| 038 | [Regression Metrics](Day-038-Regression-Metrics/README.md) | 3 |
| 039 | [The Bias-Variance Trade-off and Learning Curves](Day-039-The-Bias-Variance-Trade-off-and-Learning-Curves/README.md) | 3 |

## Classification (Day 40 – Day 50)

_Predict categories: logistic regression, metrics, KNN, Naive Bayes, SVM, decision trees and imbalanced data._

| Day | Topic | Files |
|-----|-------|-------|
| 040 | [Logistic Regression](Day-040-Logistic-Regression/README.md) | 3 |
| 041 | [Multiclass Classification: One-vs-Rest and Softmax](Day-041-Multiclass-Classification-One-vs-Rest-and-Softmax/README.md) | 3 |
| 042 | [Classification Metrics: Confusion Matrix, Precision, Recall and F1](Day-042-Classification-Metrics-Confusion-Matrix-Precision-Recall-and-F1/README.md) | 3 |
| 043 | [ROC-AUC, Precision-Recall Curves, Thresholds and Calibration](Day-043-ROC-AUC-Precision-Recall-Curves-Thresholds-and-Calibration/README.md) | 3 |
| 044 | [K-Nearest Neighbors (KNN)](Day-044-K-Nearest-Neighbors-KNN/README.md) | 3 |
| 045 | [Naive Bayes Classifiers](Day-045-Naive-Bayes-Classifiers/README.md) | 3 |
| 046 | [Support Vector Machines (Linear SVM)](Day-046-Support-Vector-Machines-Linear-SVM/README.md) | 3 |
| 047 | [SVM Kernels: Non-Linear Decision Boundaries](Day-047-SVM-Kernels-Non-Linear-Decision-Boundaries/README.md) | 3 |
| 048 | [Decision Trees: How They Split](Day-048-Decision-Trees-How-They-Split/README.md) | 3 |
| 049 | [Decision Trees: Pruning, Regression Trees and Visualization](Day-049-Decision-Trees-Pruning-Regression-Trees-and-Visualization/README.md) | 3 |
| 050 | [Handling Imbalanced Data](Day-050-Handling-Imbalanced-Data/README.md) | 3 |

## Ensembles and Model Selection (Day 51 – Day 61)

_Combine models (bagging, boosting, stacking), validate properly, tune hyperparameters and explain predictions._

| Day | Topic | Files |
|-----|-------|-------|
| 051 | [Ensemble Learning: Voting and Averaging](Day-051-Ensemble-Learning-Voting-and-Averaging/README.md) | 3 |
| 052 | [Bagging and Random Forest](Day-052-Bagging-and-Random-Forest/README.md) | 3 |
| 053 | [Random Forest Deep Dive: Feature Importance and Permutation Importance](Day-053-Random-Forest-Deep-Dive-Feature-Importance-and-Permutation-Importance/README.md) | 3 |
| 054 | [Boosting: AdaBoost](Day-054-Boosting-AdaBoost/README.md) | 3 |
| 055 | [Gradient Boosting (From Scratch)](Day-055-Gradient-Boosting-From-Scratch/README.md) | 3 |
| 056 | [XGBoost](Day-056-XGBoost/README.md) | 3 |
| 057 | [LightGBM and CatBoost](Day-057-LightGBM-and-CatBoost/README.md) | 3 |
| 058 | [Stacking and Blending](Day-058-Stacking-and-Blending/README.md) | 3 |
| 059 | [Cross-Validation Strategies](Day-059-Cross-Validation-Strategies/README.md) | 3 |
| 060 | [Hyperparameter Tuning: Grid, Random, Successive Halving and Bayesian Search](Day-060-Hyperparameter-Tuning-Grid-Random-Successive-Halving-and-Bayesian-Search/README.md) | 3 |
| 061 | [Model Interpretability and Explainable AI](Day-061-Model-Interpretability-and-Explainable-AI/README.md) | 3 |

## Unsupervised Learning (Day 62 – Day 71)

_Find structure without labels: clustering, dimensionality reduction, anomaly detection, association rules and semi-supervised learning._

| Day | Topic | Files |
|-----|-------|-------|
| 062 | [K-Means Clustering](Day-062-K-Means-Clustering/README.md) | 3 |
| 063 | [Hierarchical Clustering](Day-063-Hierarchical-Clustering/README.md) | 3 |
| 064 | [DBSCAN and Density-Based Clustering](Day-064-DBSCAN-and-Density-Based-Clustering/README.md) | 3 |
| 065 | [Gaussian Mixture Models and the EM Algorithm](Day-065-Gaussian-Mixture-Models-and-the-EM-Algorithm/README.md) | 3 |
| 066 | [Principal Component Analysis (PCA)](Day-066-Principal-Component-Analysis-PCA/README.md) | 3 |
| 067 | [t-SNE, UMAP and Manifold Learning](Day-067-t-SNE-UMAP-and-Manifold-Learning/README.md) | 3 |
| 068 | [Other Dimensionality Reduction: LDA, Truncated SVD, NMF and Kernel PCA](Day-068-Other-Dimensionality-Reduction-LDA-Truncated-SVD-NMF-and-Kernel-PCA/README.md) | 3 |
| 069 | [Anomaly Detection](Day-069-Anomaly-Detection/README.md) | 3 |
| 070 | [Association Rules and Market Basket Analysis](Day-070-Association-Rules-and-Market-Basket-Analysis/README.md) | 3 |
| 071 | [Semi-Supervised and Self-Training](Day-071-Semi-Supervised-and-Self-Training/README.md) | 3 |

## Special Topics (Day 72 – Day 80)

_Time series, recommender systems, NLP, image features, reinforcement learning and online learning._

| Day | Topic | Files |
|-----|-------|-------|
| 072 | [Time Series Basics: Trend, Seasonality and Stationarity](Day-072-Time-Series-Basics-Trend-Seasonality-and-Stationarity/README.md) | 3 |
| 073 | [Time Series Forecasting: Baselines, ARIMA, Exponential Smoothing and ML](Day-073-Time-Series-Forecasting-Baselines-ARIMA-Exponential-Smoothing-and-ML/README.md) | 3 |
| 074 | [Recommender Systems](Day-074-Recommender-Systems/README.md) | 3 |
| 075 | [NLP Basics: Text Preprocessing](Day-075-NLP-Basics-Text-Preprocessing/README.md) | 3 |
| 076 | [Text Vectorization: Bag of Words, TF-IDF and Word Embeddings](Day-076-Text-Vectorization-Bag-of-Words-TF-IDF-and-Word-Embeddings/README.md) | 3 |
| 077 | [Text Classification and Sentiment Analysis](Day-077-Text-Classification-and-Sentiment-Analysis/README.md) | 3 |
| 078 | [Machine Learning on Images: Pixels and Features](Day-078-Machine-Learning-on-Images-Pixels-and-Features/README.md) | 3 |
| 079 | [Reinforcement Learning Basics: Bandits and Q-Learning](Day-079-Reinforcement-Learning-Basics-Bandits-and-Q-Learning/README.md) | 3 |
| 080 | [Online and Incremental Learning](Day-080-Online-and-Incremental-Learning/README.md) | 3 |

## Deep Learning (Day 81 – Day 94)

_Neural networks from scratch in NumPy, then PyTorch: CNNs, RNNs, attention, transformers, autoencoders, GANs and LLM basics._

| Day | Topic | Files |
|-----|-------|-------|
| 081 | [The Perceptron: The First Neural Network](Day-081-The-Perceptron-The-First-Neural-Network/README.md) | 3 |
| 082 | [Neural Networks: Layers, Activations and the Forward Pass](Day-082-Neural-Networks-Layers-Activations-and-the-Forward-Pass/README.md) | 3 |
| 083 | [Backpropagation: A Neural Network from Scratch in NumPy](Day-083-Backpropagation-A-Neural-Network-from-Scratch-in-NumPy/README.md) | 3 |
| 084 | [Loss Functions and Optimizers for Neural Networks](Day-084-Loss-Functions-and-Optimizers-for-Neural-Networks/README.md) | 3 |
| 085 | [Regularization in Deep Learning](Day-085-Regularization-in-Deep-Learning/README.md) | 3 |
| 086 | [PyTorch Fundamentals: Tensors and Autograd](Day-086-PyTorch-Fundamentals-Tensors-and-Autograd/README.md) | 3 |
| 087 | [PyTorch: Building and Training a Neural Network](Day-087-PyTorch-Building-and-Training-a-Neural-Network/README.md) | 3 |
| 088 | [Convolutional Neural Networks (CNNs)](Day-088-Convolutional-Neural-Networks-CNNs/README.md) | 3 |
| 089 | [Recurrent Neural Networks and LSTMs for Sequences](Day-089-Recurrent-Neural-Networks-and-LSTMs-for-Sequences/README.md) | 3 |
| 090 | [Attention and Transformers](Day-090-Attention-and-Transformers/README.md) | 3 |
| 091 | [Transfer Learning and Embeddings](Day-091-Transfer-Learning-and-Embeddings/README.md) | 3 |
| 092 | [Autoencoders](Day-092-Autoencoders/README.md) | 3 |
| 093 | [Generative Models: GANs (and Diffusion, Briefly)](Day-093-Generative-Models-GANs-and-Diffusion-Briefly/README.md) | 3 |
| 094 | [LLMs, Prompting and Retrieval-Augmented Generation (RAG)](Day-094-LLMs-Prompting-and-Retrieval-Augmented-Generation-RAG/README.md) | 3 |

## MLOps and Career (Day 95 – Day 103)

_Ship models to production, monitor them, build responsibly, and get ready for interviews._

| Day | Topic | Files |
|-----|-------|-------|
| 095 | [Saving, Loading and Versioning Models](Day-095-Saving-Loading-and-Versioning-Models/README.md) | 3 |
| 096 | [Serving Models as APIs](Day-096-Serving-Models-as-APIs/README.md) | 3 |
| 097 | [Experiment Tracking and Reproducibility](Day-097-Experiment-Tracking-and-Reproducibility/README.md) | 3 |
| 098 | [Monitoring Models in Production: Data Drift and Concept Drift](Day-098-Monitoring-Models-in-Production-Data-Drift-and-Concept-Drift/README.md) | 3 |
| 099 | [ML Project Structure, Testing ML Code and Data Validation](Day-099-ML-Project-Structure-Testing-ML-Code-and-Data-Validation/README.md) | 3 |
| 100 | [Responsible AI: Fairness, Bias, Privacy and Ethics](Day-100-Responsible-AI-Fairness-Bias-Privacy-and-Ethics/README.md) | 3 |
| 101 | [How to Approach Any ML Problem: The Complete Checklist](Day-101-How-to-Approach-Any-ML-Problem-The-Complete-Checklist/README.md) | 3 |
| 102 | [Machine Learning Interview Questions (with Answers)](Day-102-Machine-Learning-Interview-Questions-with-Answers/README.md) | 3 |
| 103 | [Common Machine Learning Mistakes (and How to Avoid Them)](Day-103-Common-Machine-Learning-Mistakes-and-How-to-Avoid-Them/README.md) | 3 |

---

Made with ❤️ by **Prasanna Kumar Pandey** · [github.com/prasanna-kumar-pandey](https://github.com/prasanna-kumar-pandey)
