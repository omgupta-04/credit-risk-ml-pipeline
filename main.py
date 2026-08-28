"""
Credit Risk Prediction - Main Pipeline
=======================================
End-to-end pipeline that runs every stage from data download to SHAP
explainability.

Usage
-----
    python main.py

Outputs
-------
    results/figures/   - all EDA, evaluation, and SHAP plots
    results/           - model_comparison.csv, classification_reports.json
"""

import os
import sys
import time
import warnings
import joblib

# Fix Windows console encoding for Unicode output
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Suppress noisy warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.feature_engineering import engineer_features
from src.eda import run_eda
from src.preprocessing import preprocess
from src.model_training import train_models
from src.evaluation import evaluate_models
from src.explainability import explain_model


def main():
    """Run the full credit-risk prediction pipeline."""
    print("=" * 65)
    print("  CREDIT RISK PREDICTION PIPELINE")
    print("=" * 65)
    pipeline_start = time.time()

    # -- Step 1: Load data ---------------------------------------------
    print("\n[STEP 1/6] Loading Data")
    df = load_data()

    # -- Step 2: Feature engineering -----------------------------------
    print("\n[STEP 2/6] Feature Engineering")
    df = engineer_features(df)

    # -- Step 3: Exploratory data analysis -----------------------------
    print("\n[STEP 3/6] Exploratory Data Analysis")
    run_eda(df)

    # -- Step 4: Preprocessing -----------------------------------------
    print("\n[STEP 4/6] Preprocessing (Split > Scale)")
    data = preprocess(df, apply_smote=False)

    # -- Step 5: Model training ----------------------------------------
    print("\n[STEP 5/6] Training Models")
    trained = train_models(data["X_train"], data["y_train"])

    # -- Step 6: Evaluation --------------------------------------------
    print("\n[STEP 6/6] Evaluation & Explainability")
    comparison = evaluate_models(
        trained, data["X_test"], data["y_test"], data["feature_names"]
    )

    # -- SHAP on LightGBM ----------------------------------------
    shap_name = "LightGBM"
    shap_model = trained[shap_name]["model"]
    explain_model(
        shap_model, shap_name,
        data["X_test"], data["feature_names"],
    )

    # -- Save the best model -------------------------------------------
    best_name = comparison.iloc[0]["Model"]
    best_model = trained[best_name]["model"]
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "best_model.joblib")
    joblib.dump(best_model, model_path)
    print(f"\n  [SAVED] Best model ({best_name}) saved -> {model_path}")

    # -- Done ----------------------------------------------------------
    elapsed = time.time() - pipeline_start
    print("\n" + "=" * 65)
    print(f"  PIPELINE COMPLETE  ({elapsed:.1f}s)")
    print(f"  Best Model: {best_name}  "
          f"(Test AUC = {comparison.iloc[0]['Test AUC']:.4f})")
    print(f"  Results -> {os.path.join(PROJECT_ROOT, 'results')}")
    print("=" * 65)


if __name__ == "__main__":
    main()
