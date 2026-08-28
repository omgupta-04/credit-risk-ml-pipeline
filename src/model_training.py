"""
Model Training
==============
Trains four classical ML models with cross-validated hyperparameter tuning.
"""

import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


PARAM_GRIDS = {
    "Logistic Regression": {
        "C": [0.001, 0.01, 0.1, 1],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
        "max_iter": [1000],
        "class_weight": ["balanced"],
    },
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "min_samples_split": [10, 20, 50],
        "min_samples_leaf": [5, 10, 20],
        "class_weight": ["balanced", "balanced_subsample"],
    },
    "XGBoost": {
        "n_estimators": [100, 150],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.01, 0.05],
        "subsample": [0.6, 0.8],
        "colsample_bytree": [0.6, 0.8],
        "min_child_weight": [3, 5, 10],
        "scale_pos_weight": [3.5],  # 78/22 class ratio
        "reg_alpha": [0, 1, 5],
        "reg_lambda": [1, 5, 10],
    },
    "LightGBM": {
        "n_estimators": [100, 150],
        "num_leaves": [10, 15, 20],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.01, 0.05],
        "subsample": [0.6, 0.8],
        "colsample_bytree": [0.6, 0.8],
        "min_child_samples": [30, 50, 100],
        "is_unbalance": [True],
        "reg_alpha": [0, 1, 5],
        "reg_lambda": [1, 5, 10],
    },
}


def _base_model(name):
    """Return an unfitted estimator by name."""
    if name == "Logistic Regression":
        return LogisticRegression(random_state=42)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=42, n_jobs=-1)
    if name == "XGBoost":
        return XGBClassifier(
            random_state=42, use_label_encoder=False,
            eval_metric="logloss", verbosity=0, n_jobs=-1,
        )
    if name == "LightGBM":
        return LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1)
    raise ValueError(f"Unknown model: {name}")


def train_models(X_train, y_train, n_iter=15):
    """
    Train all models with RandomizedSearchCV.

    Returns dict: {model_name: {"model": fitted, "best_params": dict, "cv_auc": float}}
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, param_grid in PARAM_GRIDS.items():
        print(f"\n    [>>] Training {name} ...")
        t0 = time.time()

        search = RandomizedSearchCV(
            estimator=_base_model(name),
            param_distributions=param_grid,
            n_iter=min(n_iter, _grid_size(param_grid)),
            scoring="roc_auc",
            cv=cv,
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        elapsed = time.time() - t0

        results[name] = {
            "model": search.best_estimator_,
            "best_params": search.best_params_,
            "cv_auc": search.best_score_,
        }

        print(f"       CV ROC-AUC = {search.best_score_:.4f}  ({elapsed:.1f}s)")

    return results


def _grid_size(param_grid):
    """Calculate total number of combinations in a parameter grid."""
    size = 1
    for vals in param_grid.values():
        size *= len(vals)
    return size
