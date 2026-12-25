# Day 002 · Setting Up Your ML Environment

_Foundations_

## Tools
| Tool | Purpose |
|------|---------|
| **Python 3.11+** | the language |
| **venv** or **conda** | a separate environment for each project |
| **Jupyter Notebook / JupyterLab / VS Code notebooks** | interactive experiments |
| **NumPy** | fast arrays and maths |
| **Pandas** | tables (DataFrames) |
| **Matplotlib / Seaborn** | plots |
| **SciPy / statsmodels** | scientific computing and statistics |
| **scikit-learn** | classical ML |
| **XGBoost / LightGBM** | gradient boosting |
| **PyTorch** | deep learning |
| **Google Colab / Kaggle** | free cloud notebooks with GPUs |

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyterlab && jupyter lab
```
## Reproducibility
- Set **random seeds** (`np.random.seed`, `random_state=42`, `torch.manual_seed`).
- Pin library versions in `requirements.txt`.
- Keep raw data read-only, and write every step as code.

## Where to find datasets
scikit-learn built-ins, Kaggle, the UCI ML Repository, OpenML, Hugging Face Datasets, data.gov.in.

## Examples

### Example 1: Check your installation  ([`example_1.py`](example_1.py))

```python
import importlib
import platform
import sys

print("Python", sys.version.split()[0], "on", platform.system())
for name in ["numpy", "pandas", "matplotlib", "seaborn", "scipy", "sklearn", "statsmodels",
             "xgboost", "lightgbm", "torch", "joblib", "optuna"]:
    try:
        mod = importlib.import_module(name)
        print(f"  ✅ {name:<12} {getattr(mod, '__version__', '')}")
    except ImportError:
        print(f"  ❌ {name:<12} missing -> pip install -r requirements.txt")
```

### Example 2: Reproducibility with seeds  ([`example_2.py`](example_2.py))

```python
import random
import numpy as np

def experiment(seed):
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)        # the recommended modern NumPy RNG
    return random.random(), np.random.rand(), rng.normal()

print("seed 42:", experiment(42))
print("seed 42:", experiment(42), "<- identical")
print("seed 7 :", experiment(7), "<- different")
```

### Example 3: The built-in datasets you'll use in this course  ([`example_3.py`](example_3.py))

```python
from sklearn import datasets

for loader in [datasets.load_iris, datasets.load_wine, datasets.load_breast_cancer,
               datasets.load_digits, datasets.load_diabetes]:
    d = loader()
    kind = "regression" if loader is datasets.load_diabetes else f"{len(set(d.target))} classes"
    print(f"{loader.__name__[5:]:<14} samples={d.data.shape[0]:<5} features={d.data.shape[1]:<4} {kind}")

X, y = datasets.make_classification(n_samples=1000, n_features=10, n_informative=4, random_state=0)
print("Synthetic data generators: make_classification ->", X.shape, "| also make_regression, make_blobs, make_moons")
```

## Practice

1. Create a virtual environment and install `requirements.txt`.
2. Open a Jupyter notebook and run Example 3 in it.
3. Download any CSV dataset from Kaggle and open it with Pandas.

---

[⬅ Day 001](../Day-001-What-is-Machine-Learning/README.md) · [🏠 Home](../README.md) · [Day 003 ➡](../Day-003-NumPy-Arrays-The-Foundation-of-ML/README.md)
