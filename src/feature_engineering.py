"""
Feature Engineering
===================
Creates domain-specific features from raw credit-card repayment data.
All features are added before train/test split to avoid look-ahead bias
(they use only the client's own historical data, not future information).
"""

import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features to the dataframe.

    New Features:
    - UTILIZATION_RATIO: average bill / credit limit (higher = riskier)
    - AVG_PAY_DELAY: mean repayment status over 6 months
    - MAX_PAY_DELAY: worst single-month repayment status
    - MONTHS_DELINQUENT: count of months with PAY > 0 (late)
    - PAY_RATIO_1..6: payment / bill ratio each month
    - AVG_PAY_RATIO: mean of monthly payment ratios
    - BILL_AMT_TREND: slope of bill amounts (positive = growing debt)
    - PAY_AMT_TREND: slope of payment amounts
    - BILL_PAY_DIFF: avg(bill) - avg(payment)
    - AGE_GROUP: bucketed age
    """
    df = df.copy()

    pay_cols = [f"PAY_{i}" for i in range(1, 7)]
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]

    # -- Utilization ratio --
    avg_bill = df[bill_cols].mean(axis=1)
    df["UTILIZATION_RATIO"] = (avg_bill / df["LIMIT_BAL"]).replace(
        [np.inf, -np.inf], 0
    )

    # -- Repayment delay statistics --
    df["AVG_PAY_DELAY"] = df[pay_cols].mean(axis=1)
    df["MAX_PAY_DELAY"] = df[pay_cols].max(axis=1)
    df["MONTHS_DELINQUENT"] = (df[pay_cols] > 0).sum(axis=1)

    # -- Monthly payment / bill ratios --
    for i in range(1, 7):
        bill = df[f"BILL_AMT{i}"]
        pay = df[f"PAY_AMT{i}"]
        ratio = np.where(bill > 0, pay / bill, 0.0)
        df[f"PAY_RATIO_{i}"] = np.clip(ratio, 0, 10)  # cap extreme values

    pay_ratio_cols = [f"PAY_RATIO_{i}" for i in range(1, 7)]
    df["AVG_PAY_RATIO"] = df[pay_ratio_cols].mean(axis=1)

    # -- Bill & payment trends (simple slope using positions 1-6) --
    positions = np.arange(1, 7)
    df["BILL_AMT_TREND"] = df[bill_cols].apply(
        lambda row: np.polyfit(positions, row.values, 1)[0], axis=1
    )
    df["PAY_AMT_TREND"] = df[amt_cols].apply(
        lambda row: np.polyfit(positions, row.values, 1)[0], axis=1
    )

    # -- Bill - payment gap --
    avg_pay = df[amt_cols].mean(axis=1)
    df["BILL_PAY_DIFF"] = avg_bill - avg_pay

    # -- Age groups --
    df["AGE_GROUP"] = pd.cut(
        df["AGE"],
        bins=[0, 25, 35, 45, 55, 100],
        labels=[0, 1, 2, 3, 4],
    ).astype(int)

    print(f"  [OK] Engineered {len(df.columns) - 23} new features "
          f"-> total {len(df.columns)} columns")

    return df
