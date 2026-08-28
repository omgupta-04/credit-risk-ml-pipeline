"""
Evaluation
==========
Comprehensive model evaluation with plots and summary tables.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, accuracy_score, recall_score, precision_score,
)

matplotlib.use("Agg")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    -> saved {name}")


def evaluate_models(trained, X_test, y_test, feature_names):
    """
    Evaluate all trained models on the held-out test set.

    Generates:
    - Combined ROC curve plot
    - Combined Precision-Recall curve plot
    - Confusion matrix for the best model
    - model_comparison.csv summary table
    - classification_reports.json
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    rows = []
    roc_data = {}
    pr_data = {}
    reports = {}

    for name, info in trained.items():
        model = info["model"]
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc_val = auc(fpr, tpr)
        ap = average_precision_score(y_test, y_prob)
        p_curve, r_curve, _ = precision_recall_curve(y_test, y_prob)

        roc_data[name] = (fpr, tpr, roc_auc_val)
        pr_data[name] = (r_curve, p_curve, ap)

        rows.append({
            "Model": name,
            "CV AUC": info["cv_auc"],
            "Test AUC": roc_auc_val,
            "Avg Precision": ap,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
        })

        reports[name] = classification_report(y_test, y_pred, output_dict=True)

    # -- Comparison table --
    comparison = (
        pd.DataFrame(rows)
        .sort_values("Test AUC", ascending=False)
        .reset_index(drop=True)
    )
    comparison.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)
    print("\n  [RESULTS] Model Comparison (sorted by Test AUC):")
    print(comparison.to_string(index=False, float_format="{:.4f}".format))

    # -- Save classification reports --
    with open(os.path.join(RESULTS_DIR, "classification_reports.json"), "w") as f:
        json.dump(reports, f, indent=2, default=str)

    # -- ROC Curve --
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]
    for (name, (fpr, tpr, roc_auc_val)), color in zip(roc_data.items(), colors):
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} (AUC = {roc_auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves - All Models", fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    _save(fig, "06_roc_curves.png")

    # -- Precision-Recall Curve --
    fig, ax = plt.subplots(figsize=(8, 6))
    for (name, (recall, precision, ap)), color in zip(pr_data.items(), colors):
        ax.plot(recall, precision, color=color, lw=2,
                label=f"{name} (AP = {ap:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves - All Models", fontsize=14)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    _save(fig, "07_precision_recall_curves.png")

    # -- Confusion Matrix (best model) --
    best_name = comparison.iloc[0]["Model"]
    best_model = trained[best_name]["model"]
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Non-Default", "Default"])
    disp.plot(cmap="Blues", ax=ax, values_format=",")
    ax.set_title(f"Confusion Matrix - {best_name} (Best)", fontsize=13)
    _save(fig, "08_confusion_matrix_best.png")

    # -- Bar chart comparison --
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics_to_plot = ["Test AUC", "Avg Precision", "F1", "Recall"]
    x = np.arange(len(comparison))
    width = 0.18
    for i, metric in enumerate(metrics_to_plot):
        ax.bar(x + i * width, comparison[metric], width,
               label=metric, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(comparison["Model"], fontsize=10)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison", fontsize=14)
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "09_model_comparison_bar.png")

    return comparison
