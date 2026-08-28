"""
Data Loader
===========
Downloads and loads the Default of Credit Card Clients dataset
from the UCI ML Repository.

Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
"""

import os
import io
import zipfile
import requests
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_CSV = os.path.join(DATA_DIR, "credit_default.csv")

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)


def download_dataset() -> str:
    """Download the dataset from UCI ML Repository."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(RAW_CSV):
        print(f"  [OK] Dataset already cached at {RAW_CSV}")
        return RAW_CSV

    print("  [>>] Downloading dataset from UCI ML Repository ...")
    resp = requests.get(UCI_URL, timeout=120)
    resp.raise_for_status()

    # Extract all files from ZIP to DATA_DIR
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(DATA_DIR)

    # Find the Excel file on disk
    excel_files = [
        f for f in os.listdir(DATA_DIR)
        if f.endswith((".xls", ".xlsx"))
    ]
    if not excel_files:
        raise FileNotFoundError("No Excel file found in the UCI archive.")

    excel_path = os.path.join(DATA_DIR, excel_files[0])

    # Choose engine based on file extension
    if excel_path.endswith(".xlsx"):
        engine = "openpyxl"
    else:
        engine = "xlrd"

    df = pd.read_excel(excel_path, header=1, engine=engine)
    df.to_csv(RAW_CSV, index=False)

    # Clean up the Excel file
    try:
        os.remove(excel_path)
    except OSError:
        pass

    print(f"  [OK] Dataset saved -> {RAW_CSV}")
    return RAW_CSV


def load_data() -> pd.DataFrame:
    """
    Load and minimally clean the credit-default dataset.

    Steps:
    1. Download if not cached.
    2. Drop the ID column.
    3. Rename the target to DEFAULT.
    4. Rename PAY_0 -> PAY_1 for consistency.
    5. Fix undocumented category codes in EDUCATION and MARRIAGE.
    """
    filepath = download_dataset()
    df = pd.read_csv(filepath)

    if "ID" in df.columns:
        df.drop(columns=["ID"], inplace=True)

    target_cols = [c for c in df.columns if "default" in c.lower()]
    if target_cols:
        df.rename(columns={target_cols[0]: "DEFAULT"}, inplace=True)

    if "PAY_0" in df.columns:
        df.rename(columns={"PAY_0": "PAY_1"}, inplace=True)

    # EDUCATION: 0, 5, 6 are undocumented -> group into "Other" (4)
    df.loc[df["EDUCATION"].isin([0, 5, 6]), "EDUCATION"] = 4
    # MARRIAGE: 0 is undocumented -> group into "Other" (3)
    df.loc[df["MARRIAGE"] == 0, "MARRIAGE"] = 3

    print(f"  [OK] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  [OK] Default rate: {df['DEFAULT'].mean():.2%}")

    return df
