"""
feature_engineering.py
=======================
Temporal and mock spatial feature engineering for the Barak Basin
flood discharge prediction pipeline (Regression).
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")


# ── Temporal Features ──────────────────────────────────────────────────────────

def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build temporal features for Barak River Basin regression.

    Features created
    ----------------
    Rainfall Lags  : rainfall at t-1, t-2, t-3, t-6
    Discharge Lags : discharge at t-1, t-2, t-3 (for autoregressive forecasting)
    Rolling stats  : 3/6/12-month mean, sum, std of rainfall
    Seasonality    : sin/cos encoding of month, is_monsoon flag
    """
    df = df.sort_values(["HYBAS_ID", "year", "month"]).reset_index(drop=True)

    # Rainfall lags
    for lag in [1, 2, 3, 6]:
        df[f"rainfall_lag_{lag}"] = (df.groupby("HYBAS_ID")["rainfall_mm"]
                                       .shift(lag))

    # Discharge lags (very important for regression)
    for lag in [1, 2, 3]:
        df[f"discharge_lag_{lag}"] = (df.groupby("HYBAS_ID")["discharge_m3s"]
                                        .shift(lag))

    # Rolling statistics for rainfall
    for w in [3, 6, 12]:
        grp = df.groupby("HYBAS_ID")["rainfall_mm"]
        df[f"rainfall_roll_mean_{w}"] = grp.transform(
            lambda x: x.rolling(w, min_periods=1).mean())
        df[f"rainfall_roll_sum_{w}"]  = grp.transform(
            lambda x: x.rolling(w, min_periods=1).sum())
        df[f"rainfall_roll_std_{w}"]  = grp.transform(
            lambda x: x.rolling(w, min_periods=1).std())

    # Cyclical month encoding
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Monsoon flag (June to September in Assam)
    df["is_monsoon"] = ((df["month"] >= 6) & (df["month"] <= 9)).astype(int)

    return df


def impute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle NaNs introduced by shift/rolling operations by filling them.
    """
    df = df.copy()
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    skip = {"HYBAS_ID", "year", "month", "discharge_m3s"}
    cols = [c for c in num_cols if c not in skip]

    # Fill NaNs with 0 for lags/rolling, else median
    for c in cols:
        if df[c].isnull().any():
            name = c.lower()
            if "lag" in name or "roll" in name:
                # For lags, backfill first to avoid zero starts, then fill remainder with 0
                df[c] = df.groupby("HYBAS_ID")[c].bfill()
                df[c] = df[c].fillna(0.0)
            else:
                df[c] = df[c].fillna(df[c].median())

    return df


def remove_leakage_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    No leakage features to remove since we aren't using future flood flags.
    Included for pipeline compatibility.
    """
    return df


# ── Spatial Features (Mocked for single basin compatibility) ───────────────────

def create_spatial_features(df: pd.DataFrame,
                             coords_df: pd.DataFrame = None,
                             k_neighbors: int = 5) -> pd.DataFrame:
    """
    Mock spatial features for a single basin so the downstream notebooks and 
    scripts run without errors.
    """
    df = df.copy()
    
    # Check if coords exist, if not merge default
    if coords_df is not None and "HYBAS_ID" in coords_df.columns:
        df = df.merge(coords_df[["HYBAS_ID", "latitude", "longitude"]].drop_duplicates("HYBAS_ID"),
                      on="HYBAS_ID", how="left")
    else:
        df["latitude"] = 24.8
        df["longitude"] = 92.8

    # Populate mock columns with equivalent values to avoid key errors in notebook
    df["neighbor_rainfall_avg"] = df["rainfall_mm"]
    df["neighbor_rainfall_max"] = df["rainfall_mm"]
    df["neighbor_rainfall_weighted"] = df["rainfall_mm"]
    df["neighbor_flood_count"] = 0.0
    df["neighbor_rainfall_std"] = 0.0
    df["spatial_rainfall_gradient"] = 0.0
    df["regional_rainfall_avg"] = df["rainfall_mm"]
    df["regional_rainfall_max"] = df["rainfall_mm"]
    df["regional_flood_rate"] = 0.0
    df["rainfall_regional_anomaly"] = 0.0
    df["spatial_saturation_index"] = df["rainfall_mm"]
    df["cumulative_spatial_rainfall"] = df["rainfall_mm"] * 1.5

    print(f"[spatial] Mocked spatial features for single Barak Basin. Shape: {df.shape}")
    return df
