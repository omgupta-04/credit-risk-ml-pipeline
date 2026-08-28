"""
Exploratory Data Analysis (EDA)
===============================
Generates and saves publication-quality plots for the credit-default dataset.
"""

import os
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import pandas as pd
import numpy as np

matplotlib.use("Agg")  # non-interactive backend for saving plots

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, "results", "figures")


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    -> saved {name}")


def plot_target_distribution(df):
    """Bar chart of default vs non-default."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["DEFAULT"].value_counts().sort_index()
    bars = ax.bar(
        ["Non-Default (0)", "Default (1)"],
        counts.values,
        color=["#2ecc71", "#e74c3c"],
        edgecolor="black",
    )
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 200,
            f"{count:,}\n({count / len(df):.1%})",
            ha="center", fontsize=11,
        )
    ax.set_title("Target Distribution - Class Imbalance", fontsize=14)
    ax.set_ylabel("Count")
    _save(fig, "01_target_distribution.png")


def plot_correlation_heatmap(df):
    """Heatmap of Pearson correlations for numeric features."""
    fig, ax = plt.subplots(figsize=(16, 14))
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, cmap="RdBu_r", center=0,
        linewidths=0.5, ax=ax, fmt=".1f",
        annot=False,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14)
    _save(fig, "02_correlation_heatmap.png")


def plot_default_rate_by_category(df):
    """Default rate broken down by SEX, EDUCATION, MARRIAGE."""
    cat_maps = {
        "SEX": {1: "Male", 2: "Female"},
        "EDUCATION": {1: "Graduate", 2: "University", 3: "High School", 4: "Other"},
        "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (col, mapping) in zip(axes, cat_maps.items()):
        rates = (
            df.groupby(col)["DEFAULT"]
            .mean()
            .rename(index=mapping)
            .sort_values(ascending=False)
        )
        bars = ax.bar(rates.index, rates.values, color="#3498db", edgecolor="black")
        for bar, val in zip(bars, rates.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.1%}",
                ha="center", fontsize=10,
            )
        ax.set_title(f"Default Rate by {col}", fontsize=13)
        ax.set_ylabel("Default Rate")
        ax.set_ylim(0, rates.max() * 1.25)

    fig.tight_layout()
    _save(fig, "03_default_rate_by_category.png")


def plot_numerical_distributions(df):
    """Histograms of key numerical features, split by default status."""
    num_feats = ["LIMIT_BAL", "AGE", "UTILIZATION_RATIO", "AVG_PAY_DELAY",
                 "MONTHS_DELINQUENT", "AVG_PAY_RATIO"]
    num_feats = [f for f in num_feats if f in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.ravel()

    for i, feat in enumerate(num_feats):
        ax = axes[i]
        for label, color in [(0, "#2ecc71"), (1, "#e74c3c")]:
            subset = df[df["DEFAULT"] == label][feat].dropna()
            ax.hist(subset, bins=40, alpha=0.6, color=color,
                    label=f"{'Default' if label else 'Non-Default'}", density=True)
        ax.set_title(feat, fontsize=12)
        ax.legend(fontsize=8)

    for j in range(len(num_feats), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions by Default Status", fontsize=14, y=1.02)
    fig.tight_layout()
    _save(fig, "04_numerical_distributions.png")


def plot_repayment_status(df):
    """Default rate by worst repayment status (PAY_1)."""
    if "PAY_1" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    rates = df.groupby("PAY_1")["DEFAULT"].mean().sort_index()
    counts = df.groupby("PAY_1")["DEFAULT"].count()

    bars = ax.bar(rates.index.astype(str), rates.values,
                  color="#e67e22", edgecolor="black")
    for bar, val, cnt in zip(bars, rates.values, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.0%}\n(n={cnt:,})",
            ha="center", fontsize=9,
        )
    ax.set_title("Default Rate by Most Recent Repayment Status (PAY_1)", fontsize=13)
    ax.set_xlabel("Repayment Status (-2=no usage, -1=paid, 0=revolving, 1+=months late)")
    ax.set_ylabel("Default Rate")
    _save(fig, "05_repayment_status.png")


def run_eda(df):
    """Run all EDA plots and save to results/figures/."""
    print("\n  [EDA] Generating EDA plots ...")
    plot_target_distribution(df)
    plot_correlation_heatmap(df)
    plot_default_rate_by_category(df)
    plot_numerical_distributions(df)
    plot_repayment_status(df)
    print(f"  [OK] All EDA plots saved to {FIG_DIR}")

