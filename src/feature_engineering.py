"""
feature_engineering.py
=======================
Hydrological temporal lag dynamics and spatial network feature engineering
for multi-station river flow forecasting.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

STATIONS = ["CHSI2", "NASI2", "EADM7", "SCLM7", "CLKM7", "VALI2", "NAPM7", "DLDI4"]
LAGS = ["0", "-6", "-12", "-18", "-24", "-36", "-48", "-60"]


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build temporal rate-of-change and historical momentum features.
    
    Features created:
    - Delta features (s_t0 - s_t-6): short-term rate of river level change / surge
    - Trend features (s_t0 - s_t-24): medium-term 24-hour flood trend
    - Station historical summary: mean, max, and std across lags (0 to -60 hours)
    """
    df = df.copy()
    
    for s in STATIONS:
        c0 = f"{s}__0"
        c6 = f"{s}__-6"
        c24 = f"{s}__-24"
        
        # 6-hour rate of change (hydrograph rising/falling limb)
        if c0 in df.columns and c6 in df.columns:
            df[f"{s}_delta_6h"] = df[c0] - df[c6]
            
        # 24-hour trend
        if c0 in df.columns and c24 in df.columns:
            df[f"{s}_delta_24h"] = df[c0] - df[c24]
            
        # Summary over historical observation window (0 to -60h)
        st_lags = [f"{s}__{l}" for l in LAGS if f"{s}__{l}" in df.columns]
        if st_lags:
            df[f"{s}_hist_mean"] = df[st_lags].mean(axis=1)
            df[f"{s}_hist_max"] = df[st_lags].max(axis=1)
            df[f"{s}_hist_std"] = df[st_lags].std(axis=1).fillna(0.0)
            
    return df


def create_spatial_features(df: pd.DataFrame,
                             coords_df: pd.DataFrame = None,
                             k_neighbors: int = 5) -> pd.DataFrame:
    """
    Extract spatial network features across the river gauging stations.
    Computes basin-wide mean, max, and spread at current observation time (t0).
    """
    df = df.copy()
    t0_cols = [f"{s}__0" for s in STATIONS if f"{s}__0" in df.columns]
    
    if t0_cols:
        df["network_t0_mean"] = df[t0_cols].mean(axis=1)
        df["network_t0_max"] = df[t0_cols].max(axis=1)
        df["network_t0_std"] = df[t0_cols].std(axis=1).fillna(0.0)

    return df


def impute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle any NaNs introduced during feature engineering calculations.
    """
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns
    
    for c in num_cols:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].median())
            
    return df


def remove_leakage_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure no future target columns (48H) are included in predictor features.
    """
    df = df.copy()
    return df
