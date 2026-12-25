# Day 060 · Hyperparameter Tuning: Grid, Random, Successive Halving and Bayesian Search — Bayesian optimisation with Optuna
# Run: python example_3.py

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
