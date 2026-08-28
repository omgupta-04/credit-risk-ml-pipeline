"""
Preprocessing
=============
Handles train/test splitting, scaling, and class-imbalance correction.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Features that should be treated as categorical (already int-coded)
CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE", "AGE_GROUP"]


def preprocess(df, test_size=0.20, random_state=42, apply_smote=True):
    """
    Prepare data for modelling.

    Steps:
    1. Separate features (X) and target (y).
    2. Stratified train/test split.
    3. Standard-scale numerical columns (fit on train only).
    4. Optionally apply SMOTE to the training set only.
    """
    # -- Separate X / y --
    y = df["DEFAULT"].values
    X = df.drop(columns=["DEFAULT"])
    feature_names = list(X.columns)

    # -- Train / test split --
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"  [OK] Train: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")
    print(f"       Train default rate: {y_train.mean():.2%}")

    # -- Scaling (numerical features only) --
    cat_feats = [c for c in CATEGORICAL_FEATURES if c in feature_names]
    num_feats = [c for c in feature_names if c not in cat_feats]

    scaler = StandardScaler()
    X_train[num_feats] = scaler.fit_transform(X_train[num_feats])
    X_test[num_feats] = scaler.transform(X_test[num_feats])

    # -- SMOTE (training set only) --
    if apply_smote:
        sm = SMOTE(random_state=random_state)
        X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
        print(f"  [OK] SMOTE applied -> train size: {X_train_res.shape[0]:,} "
              f"(balanced 50/50)")
    else:
        X_train_res, y_train_res = X_train.values, y_train

    X_train_np = (
        X_train_res if isinstance(X_train_res, np.ndarray)
        else X_train_res.values
    )
    X_test_np = X_test.values

    return {
        "X_train": X_train_np,
        "X_test": X_test_np,
        "y_train": y_train_res if isinstance(y_train_res, np.ndarray) else y_train_res,
        "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler,
    }

