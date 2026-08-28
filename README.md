# Credit Risk Prediction

> End-to-end Machine Learning pipeline for predicting credit card default using classical ML models with SHAP explainability.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Problem Statement

Credit risk assessment is a critical task in the financial industry. Banks and financial institutions need to predict the probability that a customer will default on their credit card payments to make informed lending decisions and manage portfolio risk.

This project builds and compares **four classical ML models** to predict whether a credit card client will default on their next payment, using 6 months of historical repayment behaviour, billing, and demographic data.

## Dataset

**[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)** from the UCI ML Repository.

| Property | Value |
|---|---|
| Samples | 30,000 |
| Features | 24 (raw) / 39 (after engineering) |
| Target | Binary - default (1) vs non-default (0) |
| Class Balance | 22% default / 78% non-default |
| Source | Taiwan, 2005 |

**Key Features:**
- `LIMIT_BAL` - Credit limit
- `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` - Demographics
- `PAY_1` to `PAY_6` - Repayment status (past 6 months)
- `BILL_AMT1` to `BILL_AMT6` - Monthly bill amounts
- `PAY_AMT1` to `PAY_AMT6` - Monthly payment amounts

> The dataset is **automatically downloaded** when you run the pipeline.

---

## Project Structure

```
credit-risk-prediction/
|-- README.md                  # This file
|-- requirements.txt           # Python dependencies
|-- .gitignore                 # Git ignore rules
|-- main.py                    # Full pipeline orchestrator
|-- src/
|   |-- __init__.py
|   |-- data_loader.py         # Download & load dataset from UCI
|   |-- feature_engineering.py # Domain-specific feature creation
|   |-- eda.py                 # Exploratory Data Analysis plots
|   |-- preprocessing.py       # Scaling, splitting, SMOTE
|   |-- model_training.py      # Train 4 models with hyperparameter tuning
|   |-- evaluation.py          # ROC, PR curves, confusion matrix, reports
|   |-- explainability.py      # SHAP analysis (summary, waterfall, dependence)
|-- results/
|   |-- figures/               # All generated plots
|   |-- model_comparison.csv   # Model metrics comparison
|   |-- classification_reports.json
|-- models/
|   |-- best_model.joblib      # Saved best model
|-- data/                      # Downloaded dataset (gitignored)
```

---

## Installation & Usage

```bash
# Clone the repository
git clone https://github.com/<your-username>/credit-risk-prediction.git
cd credit-risk-prediction

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (downloads data automatically)
python main.py
```

The pipeline takes ~3-4 minutes and outputs all plots to `results/figures/`.

---

## Feature Engineering

16 domain-specific features were engineered from the raw data:

| Feature | Description | Rationale |
|---|---|---|
| `UTILIZATION_RATIO` | Avg bill / credit limit | Higher utilization = higher risk |
| `AVG_PAY_DELAY` | Mean repayment status (6 months) | Captures chronic late payment |
| `MAX_PAY_DELAY` | Worst single-month delay | Captures severity |
| `MONTHS_DELINQUENT` | Count of months with late payment | Frequency of delinquency |
| `PAY_RATIO_1..6` | Payment / bill ratio per month | Are they paying down debt? |
| `AVG_PAY_RATIO` | Mean payment ratio | Overall repayment behaviour |
| `BILL_AMT_TREND` | Slope of bill amounts over time | Growing debt = risky |
| `PAY_AMT_TREND` | Slope of payments over time | Declining payments = risky |
| `BILL_PAY_DIFF` | Avg(bill) - Avg(payment) | Net debt accumulation |
| `AGE_GROUP` | Bucketed age | Age-based risk segmentation |

---

## Exploratory Data Analysis

### Target Distribution (Class Imbalance)
![Target Distribution](results/figures/01_target_distribution.png)

The dataset is imbalanced with ~78% non-default and ~22% default. This is handled using **SMOTE oversampling** on the training set only.

### Default Rate by Demographics
![Default Rate by Category](results/figures/03_default_rate_by_category.png)

### Default Rate by Repayment Status
![Repayment Status](results/figures/05_repayment_status.png)

Clients with `PAY_1 >= 2` (2+ months late) have dramatically higher default rates, confirming repayment history as a strong predictor.

### Feature Distributions by Default Status
![Numerical Distributions](results/figures/04_numerical_distributions.png)

---

## Methodology

### Pipeline Overview

```
Raw Data --> Feature Engineering --> EDA --> Train/Test Split (80/20, stratified)
    --> StandardScaler (fit on train) --> SMOTE (train only)
    --> Model Training (RandomizedSearchCV, 5-fold CV)
    --> Evaluation on original test set --> SHAP Explainability
```

### Key Design Decisions

- **SMOTE applied only on training data** - prevents data leakage
- **Stratified split** - preserves class distribution
- **StandardScaler fit on train** - no information leakage from test set
- **RandomizedSearchCV** - efficient hyperparameter search with 5-fold CV
- **Evaluation on unmodified test set** - reflects real-world performance

### Models Trained

| Model | Key Hyperparameters Tuned |
|---|---|
| Logistic Regression | C, class_weight |
| Random Forest | n_estimators, max_depth, min_samples_split/leaf, class_weight |
| XGBoost | learning_rate, max_depth, n_estimators, subsample, scale_pos_weight |
| LightGBM | learning_rate, num_leaves, n_estimators, subsample, is_unbalance |

---

## Results

### Model Comparison

| Model | CV AUC | Test AUC | Avg Precision | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| **LightGBM** | 0.9379 | **0.7705** | **0.5465** | **0.8118** | **0.6078** | 0.4205 | 0.4971 |
| XGBoost | 0.9381 | 0.7583 | 0.5214 | 0.8000 | 0.5649 | 0.4167 | 0.4796 |
| Random Forest | 0.9348 | 0.7525 | 0.5206 | 0.7913 | 0.5319 | 0.4717 | 0.5000 |
| Logistic Regression | 0.7907 | 0.7291 | 0.4817 | 0.7340 | 0.4255 | 0.5787 | 0.4904 |

**LightGBM** achieves the best Test AUC (0.7705) and Average Precision (0.5465).

### ROC Curves
![ROC Curves](results/figures/06_roc_curves.png)

### Precision-Recall Curves
![PR Curves](results/figures/07_precision_recall_curves.png)

### Confusion Matrix (Best Model - LightGBM)
![Confusion Matrix](results/figures/08_confusion_matrix_best.png)

### Model Comparison Chart
![Model Comparison](results/figures/09_model_comparison_bar.png)

---

## Explainability (SHAP)

SHAP (SHapley Additive exPlanations) values provide transparent, interpretable explanations for model predictions.

### SHAP Feature Importance
![SHAP Importance](results/figures/11_shap_feature_importance.png)

**Top predictors:** Repayment history features (`PAY_1`, `AVG_PAY_DELAY`, `MONTHS_DELINQUENT`) dominate, confirming domain knowledge that past repayment behaviour is the strongest signal for future default.

### SHAP Summary (Beeswarm)
![SHAP Summary](results/figures/10_shap_summary.png)

Each dot represents one client. Red = high feature value, blue = low. Features pushing predictions right increase default probability.

### SHAP Waterfall (Single Prediction)
![SHAP Waterfall](results/figures/12_shap_waterfall.png)

Shows how individual features contribute to a single client's default prediction, starting from the base rate.

### SHAP Dependence Plots
![SHAP Dependence 1](results/figures/13_shap_dependence_top1.png)
![SHAP Dependence 2](results/figures/13_shap_dependence_top2.png)

---

## Key Findings & Business Insights

1. **Repayment history is king** - Past payment behaviour (PAY_1, AVG_PAY_DELAY) is far more predictive than demographics or credit limit.
2. **2+ months late = high risk** - Clients who have been 2+ months late on any payment in the past 6 months have default rates exceeding 60%.
3. **Utilization ratio matters** - Higher credit utilization correlates with increased default risk.
4. **Tree-based models outperform** - Ensemble methods (LightGBM, XGBoost, Random Forest) significantly outperform Logistic Regression, suggesting non-linear relationships in the data.
5. **Class imbalance is critical** - SMOTE on training data helped models learn minority class patterns without leaking test information.

---

## Tech Stack

- **Python 3.8+**
- **pandas / numpy** - Data manipulation
- **scikit-learn** - Preprocessing, model training, evaluation
- **XGBoost / LightGBM** - Gradient boosting models
- **SHAP** - Model explainability
- **matplotlib / seaborn** - Visualization
- **imbalanced-learn** - SMOTE oversampling

---

## Future Improvements

- [ ] Implement Weight of Evidence (WOE) / Information Value (IV) scorecard
- [ ] Add Optuna for Bayesian hyperparameter optimization
- [ ] Deploy as a Streamlit web app for interactive predictions
- [ ] Experiment with cost-sensitive learning (custom loss functions)
- [ ] Add threshold optimization for business-specific precision/recall tradeoffs
- [ ] Test on more recent credit datasets

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- Dataset: [UCI ML Repository - Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- Original Paper: Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.

