"""
preprocessing.py
================
Data cleaning, imputation, and outlier handling for the multi-station
hydrological river telemetry flood forecasting pipeline (Regression).
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# ── Missing Value Imputation ───────────────────────────────────────────────────

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values in hydrological sensor telemetry data.
    Uses sequential forward-fill (carry forward recent valid sensor measurement),
    followed by back-fill, and finally column medians for any remaining nulls.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclude ID if present
    if "id" in numeric_cols:
        numeric_cols.remove("id")

    # Time-series temporal forward fill then back fill
    df[numeric_cols] = df[numeric_cols].ffill().bfill()
    
    # Global column median fallback
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    return df


# ── Outlier Clipping ───────────────────────────────────────────────────────────

def clip_outliers(df: pd.DataFrame,
                  cols: list = None,
                  iqr_factor: float = 2.0) -> pd.DataFrame:
    """
    Winsorize continuous sensor columns to [Q1 - k*IQR, Q3 + k*IQR].
    Ensures non-negative lower bounds for physical hydrological gauge measurements.
    """
    df = df.copy()
    if cols is None:
        # Clip only predictor feature columns (avoid altering target values)
        cols = [c for c in df.select_dtypes(include=[np.number]).columns if "48H" not in c and c != "id"]

    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lb, ub = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
        
        # Physical hydrological lower bound: non-negative
        lb = max(0.0, lb)
            
        n_out = ((df[col] < lb) | (df[col] > ub)).sum()
        df[col] = df[col].clip(lb, ub)
        if n_out > 0:
            print(f"  [clip] {col}: clipped {n_out} outliers ({n_out/len(df)*100:.2f}%)")

    return df


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def preprocess_pipeline(csv_path: str) -> pd.DataFrame:
    """
    Run the complete preprocessing pipeline on the hydrological dataset.

    Parameters
    ----------
    csv_path : path to train.csv or test.csv

    Returns
    -------
    Clean, imputed, outlier-clipped DataFrame ready for feature engineering
    """
    df = pd.read_csv(csv_path)
    print(f"[preprocess] Loaded {df.shape[0]:,} rows × {df.shape[1]} cols from {csv_path}")

    nulls_before = df.isnull().sum().sum()
    df = impute_missing(df)
    nulls_after = df.isnull().sum().sum()
    print(f"[preprocess] Missing values imputed: {nulls_before:,} -> {nulls_after:,}")

    df = clip_outliers(df)

    print(f"[preprocess] Preprocessing completed. Clean shape: {df.shape}")
    return df
