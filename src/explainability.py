"""
Explainability (SHAP)
=====================
Generates SHAP-based explanations for the best-performing model.
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import shap

matplotlib.use("Agg")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "results", "figures")


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    -> saved {name}")


def explain_model(model, model_name, X_test, feature_names, max_samples=500):
    """
    Generate SHAP explanation plots for the given model.

    Plots:
    1. Summary (beeswarm) - feature impact distribution
    2. Bar - mean |SHAP value| per feature
    3. Waterfall - single-prediction breakdown
    4. Dependence - top-3 features vs. SHAP value
    """
    print(f"\n  [SHAP] Computing SHAP values for {model_name} ...")
    os.makedirs(FIG_DIR, exist_ok=True)

    # Sub-sample for speed
    idx = np.random.default_rng(42).choice(
        len(X_test), size=min(max_samples, len(X_test)), replace=False
    )
    X_sample = X_test[idx]

    # Choose the right explainer
    model_type = type(model).__name__
    if model_type in ("XGBClassifier", "LGBMClassifier", "RandomForestClassifier"):
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_sample)

    shap_values = explainer.shap_values(X_sample)

    # For binary classifiers, shap_values may be a list [class0, class1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # class 1 = default

    # 1. Summary (beeswarm) plot
    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        show=False, max_display=20,
    )
    plt.title(f"SHAP Summary - {model_name}", fontsize=13)
    plt.tight_layout()
    _save(fig, "10_shap_summary.png")

    # 2. Bar (mean |SHAP|)
    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        plot_type="bar",
        show=False, max_display=20,
    )
    plt.title(f"SHAP Feature Importance - {model_name}", fontsize=13)
    plt.tight_layout()
    _save(fig, "11_shap_feature_importance.png")

    # 3. Waterfall (single prediction)
    try:
        explanation = shap.Explanation(
            values=shap_values,
            base_values=(
                explainer.expected_value[1]
                if isinstance(explainer.expected_value, (list, np.ndarray))
                   and len(explainer.expected_value) > 1
                else explainer.expected_value
            ),
            data=X_sample,
            feature_names=feature_names,
        )
        fig = plt.figure(figsize=(10, 8))
        shap.waterfall_plot(explanation[0], show=False, max_display=15)
        plt.title(f"SHAP Waterfall - Single Prediction ({model_name})", fontsize=12)
        plt.tight_layout()
        _save(fig, "12_shap_waterfall.png")
    except Exception as e:
        print(f"    [WARN] Waterfall plot skipped: {e}")

    # 4. Dependence plots (top 3 features)
    mean_abs = np.abs(shap_values).mean(axis=0)
    top3_idx = np.argsort(mean_abs)[-3:][::-1]

    for rank, fi in enumerate(top3_idx, 1):
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            fi, shap_values, X_sample,
            feature_names=feature_names,
            ax=ax, show=False,
        )
        ax.set_title(
            f"SHAP Dependence - {feature_names[fi]} ({model_name})", fontsize=12
        )
        plt.tight_layout()
        _save(fig, f"13_shap_dependence_top{rank}.png")

    print(f"  [OK] SHAP plots saved to {FIG_DIR}")

