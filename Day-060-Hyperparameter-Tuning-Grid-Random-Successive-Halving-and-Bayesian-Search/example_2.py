# Day 060 · Hyperparameter Tuning: Grid, Random, Successive Halving and Bayesian Search — Successive halving
# Run: python example_2.py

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
