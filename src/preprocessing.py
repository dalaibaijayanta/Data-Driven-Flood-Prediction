"""
preprocessing.py
================
Data cleaning, imputation, and outlier handling for the Barak Basin
flood discharge prediction pipeline (Regression).
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# ── Missing Value Imputation ───────────────────────────────────────────────────

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values using historical median values.
    """
    df = df.copy()
    numeric_cols = ["rainfall_mm", "tmax_value", "solar_radiation", "humidity", "evapotranspiration", "discharge_m3s"]
    
    for col in numeric_cols:
        if col not in df.columns:
            continue
        # Fill missing values using month-specific median first
        month_med = df.groupby("month")[col].transform("median")
        df[col] = df[col].fillna(month_med)
        # Fill remaining with global median
        df[col] = df[col].fillna(df[col].median())

    return df


# ── Outlier Clipping ───────────────────────────────────────────────────────────

def clip_outliers(df: pd.DataFrame,
                  cols: list = None,
                  iqr_factor: float = 1.5) -> pd.DataFrame:
    """
    Winsorize continuous columns to [Q1 - k*IQR, Q3 + k*IQR].
    """
    df = df.copy()
    cols = cols or ["rainfall_mm", "tmax_value", "solar_radiation", "humidity", "evapotranspiration", "discharge_m3s"]

    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lb, ub = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
        
        # We don't want to clip discharge or rainfall below zero as they are physically non-negative
        if col in ["rainfall_mm", "discharge_m3s", "solar_radiation", "evapotranspiration"]:
            lb = max(0.0, lb)
            
        n_out = ((df[col] < lb) | (df[col] > ub)).sum()
        df[col] = df[col].clip(lb, ub)
        print(f"  [clip] {col}: clipped {n_out} outliers ({n_out/len(df)*100:.2f}%)")

    return df


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def preprocess_pipeline(csv_path: str) -> pd.DataFrame:
    """
    Run the complete preprocessing pipeline on the Barak Basin dataset.

    Parameters
    ----------
    csv_path : path to barak_basin_data.csv

    Returns
    -------
    Clean, outlier-clipped DataFrame ready for feature engineering
    """
    df = pd.read_csv(csv_path)
    print(f"[preprocess] Loaded {df.shape[0]:,} rows × {df.shape[1]} cols")

    df = impute_missing(df)
    df = clip_outliers(df)

    print(f"[preprocess] Done. Shape: {df.shape}")
    return df
