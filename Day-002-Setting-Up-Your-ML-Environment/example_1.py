# Day 002 · Setting Up Your ML Environment — Check your installation
# Run: python example_1.py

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
