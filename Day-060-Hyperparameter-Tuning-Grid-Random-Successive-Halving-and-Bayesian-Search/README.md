# Day 060 · Hyperparameter Tuning: Grid, Random, Successive Halving and Bayesian Search

_Ensembles and Model Selection_

| Method | How it works | When to use it |
|--------|--------------|----------------|
| **GridSearchCV** | tries every combination | few parameters, small grids |
| **RandomizedSearchCV** | samples from distributions | many parameters (often finds a good setting faster) |
| **HalvingGridSearchCV / HalvingRandomSearchCV** | successive halving: start many candidates on little data, keep the best | large search spaces |
| **Bayesian optimisation (Optuna, hyperopt)** | a model of the score guides the next trial | expensive models (boosting, neural nets) |

## Tips
- Search learning rates and regularisation strengths on a **log scale** (`loguniform`).
- Use early stopping inside each trial for boosting and neural nets.
- Tune on the **validation** folds, and report on the untouched **test** set (or use nested CV).
- `n_jobs=-1` uses every CPU core.
- Look at **all** the results (`cv_results_`), not just the best, to see which parameters actually matter.

## Examples

### Example 1: Grid vs random search  ([`example_1.py`](example_1.py))

```python
import time
from scipy.stats import loguniform, randint
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

X, y = load_digits(return_X_y=True)
rf = RandomForestClassifier(random_state=0, n_jobs=-1)
t = time.perf_counter()
grid = GridSearchCV(rf, {"n_estimators": [50, 150], "max_depth": [5, 15, None], "max_features": ["sqrt", 0.3]}, cv=3).fit(X, y)
print(f"Grid:   {len(grid.cv_results_['params'])} fits x3  best={grid.best_score_:.4f} {grid.best_params_}  ({time.perf_counter() - t:.1f}s)")
t = time.perf_counter()
rnd = RandomizedSearchCV(rf, {"n_estimators": randint(50, 300), "max_depth": [5, 10, 15, 20, None], "max_features": loguniform(0.05, 0.8),
                              "min_samples_leaf": randint(1, 5)}, n_iter=12, cv=3, random_state=0).fit(X, y)
best = {k: round(float(v), 3) if isinstance(v, float) else v for k, v in rnd.best_params_.items()}
print(f"Random: 12 fits x3  best={rnd.best_score_:.4f} {best}  ({time.perf_counter() - t:.1f}s)")
```

### Example 2: Successive halving  ([`example_2.py`](example_2.py))

```python
from sklearn.datasets import make_classification
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingRandomSearchCV
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import loguniform, randint

X, y = make_classification(n_samples=8000, n_features=20, n_informative=10, random_state=0)
search = HalvingRandomSearchCV(HistGradientBoostingClassifier(random_state=0),
                               {"learning_rate": loguniform(0.01, 0.5), "max_leaf_nodes": randint(8, 64),
                                "l2_regularization": loguniform(1e-3, 10), "max_iter": randint(50, 300)},
                               factor=3, cv=3, random_state=0).fit(X, y)
for i, (n_cand, n_res) in enumerate(zip(search.n_candidates_, search.n_resources_)):
    print(f"round {i}: {n_cand:>3} candidates, each trained on {n_res} samples")
print("best:", {k: round(float(v), 3) if isinstance(v, float) else v for k, v in search.best_params_.items()}, "score:", round(search.best_score_, 4))
```

### Example 3: Bayesian optimisation with Optuna  ([`example_3.py`](example_3.py))

```python
import optuna
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
X, y = load_breast_cancer(return_X_y=True)

def objective(trial):
    params = {"n_estimators": trial.suggest_int("n_estimators", 50, 400),
              "max_depth": trial.suggest_int("max_depth", 2, 8),
              "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
              "subsample": trial.suggest_float("subsample", 0.5, 1.0),
              "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
              "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    return cross_val_score(xgb.XGBClassifier(**params, random_state=0), X, y, cv=3, scoring="roc_auc").mean()

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=20)
print("best AUC:", round(study.best_value, 4))
print("best params:", {k: round(v, 4) if isinstance(v, float) else v for k, v in study.best_params.items()})
```

## Practice

1. Turn `cv_results_` into a DataFrame and plot the score against max_depth.
2. Tune a LightGBM model with Optuna, using early stopping inside the objective.
3. Compare the best score found by grid vs random search for the same total number of fits.

---

[⬅ Day 059](../Day-059-Cross-Validation-Strategies/README.md) · [🏠 Home](../README.md) · [Day 061 ➡](../Day-061-Model-Interpretability-and-Explainable-AI/README.md)
