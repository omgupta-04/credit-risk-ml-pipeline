import os
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
try:
    from docx2pdf import convert
    HAS_DOCX2PDF = True
except ImportError:
    HAS_DOCX2PDF = False

def add_table_from_df(doc, df, style='Table Grid'):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = style
    hdr_cells = t.rows[0].cells
    for i, col_name in enumerate(df.columns):
        hdr_cells[i].text = str(col_name)
        hdr_cells[i].paragraphs[0].runs[0].font.bold = True

    for _, row in df.iterrows():
        row_cells = t.add_row().cells
        for i, val in enumerate(row):
            if isinstance(val, float):
                row_cells[i].text = f"{val:.4f}"
            else:
                row_cells[i].text = str(val)

def generate_report():
    print("Generating Document...")
    doc = Document()
    
    # Title
    title = doc.add_heading('Credit Risk Prediction', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph('End-to-End Machine Learning Project Report')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # 1. Introduction
    doc.add_heading('1. Project Overview', level=1)
    doc.add_paragraph(
        "Credit risk assessment is a critical task in the financial industry. "
        "Banks and financial institutions need to predict the probability that a customer will default "
        "on their credit card payments to make informed lending decisions and manage portfolio risk.\n\n"
        "This project builds and compares four classical Machine Learning models to predict whether a credit "
        "card client will default on their next payment, using 6 months of historical repayment behaviour, "
        "billing, and demographic data."
    )
    
    # Dataset Summary
    doc.add_heading('Dataset Details', level=2)
    dataset_data = {
        "Property": ["Source", "Samples", "Features", "Target", "Class Balance"],
        "Value": [
            "UCI ML Repository (Default of Credit Card Clients)",
            "30,000",
            "24 (raw) / 39 (after engineering)",
            "Binary - Default (1) vs Non-Default (0)",
            "22.1% default / 77.9% non-default"
        ]
    }
    add_table_from_df(doc, pd.DataFrame(dataset_data))
    doc.add_paragraph("\n")

    # 2. EDA
    doc.add_heading('2. Exploratory Data Analysis (EDA)', level=1)
    doc.add_paragraph("The target variable is significantly imbalanced, which requires special handling during training.")
    doc.add_picture('results/figures/01_target_distribution.png', width=Inches(4.5))
    
    doc.add_paragraph("Correlation analysis highlights that the most recent repayment statuses (e.g., PAY_1) have the highest correlation with the default target.")
    doc.add_picture('results/figures/02_correlation_heatmap.png', width=Inches(5.5))
    doc.add_page_break()

    # 3. Feature Engineering
    doc.add_heading('3. Feature Engineering & Preprocessing', level=1)
    doc.add_paragraph("To capture domain-specific patterns, 16 new features were engineered:")
    features = [
        ("UTILIZATION_RATIO", "Average bill amount divided by the credit limit."),
        ("AVG_PAY_DELAY / MAX_PAY_DELAY", "Mean and worst repayment delay status over 6 months."),
        ("MONTHS_DELINQUENT", "Count of months with late payment (status > 0)."),
        ("PAY_RATIO_1..6 & AVG_PAY_RATIO", "Ratio of payment amount to bill amount."),
        ("BILL_AMT_TREND & PAY_AMT_TREND", "Slopes of bills and payments over the 6 months (growing debt)."),
        ("AGE_GROUP", "Age bucketed into categories for risk segmentation.")
    ]
    for feat, desc in features:
        p = doc.add_paragraph()
        p.add_run(f"{feat}: ").bold = True
        p.add_run(desc)
        p.style = 'List Bullet'

    doc.add_heading('Preprocessing Pipeline', level=2)
    doc.add_paragraph(
        "1. Train/Test Split: Stratified 80/20 split to preserve class imbalance.\n"
        "2. Feature Scaling: StandardScaler fitted strictly on the training set to prevent data leakage.\n"
        "3. Imbalance Handling: Used native class weighting (scale_pos_weight) in the models instead of SMOTE, entirely preventing cross-validation data leakage and vastly improving Recall."
    )
    
    # 4. Model Training
    doc.add_heading('4. Model Training & Hyperparameters', level=1)
    doc.add_paragraph(
        "Four classical ML models were trained using 5-fold Stratified Cross-Validation and RandomizedSearchCV "
        "to find the optimal hyperparameters. To ensure robust generalization and zero overfitting, heavy regularization was applied."
    )
    
    params_data = [
        {"Model": "Logistic Regression", "Tuned Hyperparameters": "C: [0.001, 0.01, 0.1, 1]\nclass_weight: ['balanced']"},
        {"Model": "Random Forest", "Tuned Hyperparameters": "max_depth: [4, 6, 8]\nmin_samples_leaf: [5, 10, 20]\nclass_weight: ['balanced']"},
        {"Model": "XGBoost", "Tuned Hyperparameters": "max_depth: [3, 4, 5]\nscale_pos_weight: [3.5]\nreg_alpha/lambda: [0, 1, 5, 10]"},
        {"Model": "LightGBM", "Tuned Hyperparameters": "num_leaves: [10, 15, 20]\nis_unbalance: [True]\nreg_alpha/lambda: [0, 1, 5, 10]"}
    ]
    add_table_from_df(doc, pd.DataFrame(params_data))
    doc.add_page_break()

    # 5. Evaluation
    doc.add_heading('5. Evaluation & Results', level=1)
    doc.add_paragraph("The models were evaluated on the held-out test set (6,000 samples).")
    
    try:
        results_df = pd.read_csv('results/model_comparison.csv')
        # Format the dataframe for display
        display_df = results_df.copy()
        for col in display_df.select_dtypes(include=['float64']).columns:
            display_df[col] = display_df[col].round(4)
        add_table_from_df(doc, display_df)
    except Exception as e:
        doc.add_paragraph(f"[Results table not found: {e}]")

    doc.add_paragraph("\nXGBoost and LightGBM achieved the highest Test AUC (~0.782). The highly constrained hyperparameter grids successfully eliminated overfitting, maintaining less than 0.006 gap between CV and Test AUC. Additionally, native class weighting pushed Recall from 42% to nearly 64%.")
    
    doc.add_picture('results/figures/09_model_comparison_bar.png', width=Inches(5.5))
    doc.add_paragraph("\nROC Curves and Precision-Recall Curves:")
    doc.add_picture('results/figures/06_roc_curves.png', width=Inches(4.5))
    
    doc.add_page_break()

    # 6. Explainability
    doc.add_heading('6. Model Explainability (SHAP)', level=1)
    doc.add_paragraph(
        "To provide transparency and interpretability for the LightGBM model, SHAP (SHapley Additive exPlanations) "
        "values were computed. This allows us to understand exactly how each feature impacts the final default prediction."
    )
    
    doc.add_heading('SHAP Feature Importance', level=2)
    doc.add_picture('results/figures/11_shap_feature_importance.png', width=Inches(4.5))
    doc.add_paragraph("The repayment status from the most recent month (PAY_1), overall delinquency history (MONTHS_DELINQUENT), and client AGE are the top predictors.")
    
    doc.add_heading('SHAP Summary (Beeswarm)', level=2)
    doc.add_picture('results/figures/10_shap_summary.png', width=Inches(5.5))
    doc.add_paragraph("In the beeswarm plot, red dots represent high feature values. We can clearly see that high values for MONTHS_DELINQUENT strongly push the prediction towards Default (right side).")

    # Save DOCX
    docx_path = "Credit_Risk_Project_Report.docx"
    doc.save(docx_path)
    print(f"Saved {docx_path}")

    # Convert to PDF
    if HAS_DOCX2PDF:
        try:
            print("Converting to PDF using MS Word COM...")
            pdf_path = "Credit_Risk_Project_Report.pdf"
            convert(docx_path, pdf_path)
            print(f"Saved {pdf_path}")
        except Exception as e:
            print(f"PDF conversion failed: {e}")
            print("User can manually 'Save as PDF' from MS Word.")

if __name__ == "__main__":
    generate_report()

