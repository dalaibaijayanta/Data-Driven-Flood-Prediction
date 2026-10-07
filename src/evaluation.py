"""
evaluation.py
=============
Evaluation utilities for regression: metrics (RMSE, NSE, R2), hydrographs,
scatter plots, temporal splits, and cross-validation wrappers.
"""

import numpy as np
import pandas as pd
import matplotlib
import sys

# Only force 'Agg' backend if not in an interactive Jupyter/IPython notebook environment
try:
    from IPython import get_ipython
    if get_ipython() is None:
        matplotlib.use('Agg')
except Exception:
    matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler
import warnings
warnings.filterwarnings("ignore")


# ── Regression Hydrology Metrics ───────────────────────────────────────────────

def compute_nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Nash-Sutcliffe Efficiency (NSE) score.
    Higher is better, maximum 1.0.
    """
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    if denominator == 0:
        return 0.0
    numerator = np.sum((y_true - y_pred) ** 2)
    return float(1.0 - (numerator / denominator))


def compute_metrics(y_true, y_pred, y_proba=None, model_name: str = "",
                    split_name: str = "") -> pd.DataFrame:
    """
    Return a one-row DataFrame with regression evaluation metrics.
    Note: y_proba argument is ignored, kept for pipeline compatibility.
    """
    y_t = y_true.values if hasattr(y_true, "values") else y_true
    y_p = y_pred.values if hasattr(y_pred, "values") else y_pred
    
    rmse = np.sqrt(mean_squared_error(y_t, y_p))
    r2 = r2_score(y_t, y_p)
    nse = compute_nse(y_t, y_p)
    
    return pd.DataFrame([{
        "model":     model_name,
        "split":     split_name,
        "rmse":      rmse,
        "r2":        r2,
        "nse":       nse,
        # Compatibility keys
        "accuracy":  r2,
        "precision": rmse,
        "recall":    nse,
        "f1":        r2,
        "roc_auc":   nse
    }])


def print_report(y_true, y_pred, label: str = "") -> None:
    """Print regression metrics report."""
    if label:
        print(f"\n{'='*60}\n{label}\n{'='*60}")
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    nse = compute_nse(y_true, y_pred)
    print(f"Regression Performance Report:")
    print(f"  Root Mean Square Error (RMSE) : {rmse:.4f}")
    print(f"  Nash-Sutcliffe Efficiency (NSE): {nse:.4f}")
    print(f"  Coefficient of Determination (R²): {r2:.4f}")


# ── Visualizations ─────────────────────────────────────────────────────────────

def plot_hydrograph(y_true, y_pred, title: str = "Hydrograph (Observed vs Simulated)",
                    ax=None, save_path: str = None) -> None:
    """
    Plots a hydrograph (observed vs simulated discharge / river level).
    """
    fig, _ax = (None, ax) if ax else plt.subplots(figsize=(12, 4.5))
    
    y_t = y_true.values if hasattr(y_true, "values") else y_true
    y_p = y_pred.values if hasattr(y_pred, "values") else y_pred
    
    _ax.plot(y_t, label="Observed Streamflow", color="royalblue", alpha=0.85, linewidth=1.5)
    _ax.plot(y_p, label="Model Forecast (+48h)", color="crimson", alpha=0.85, linestyle="--", linewidth=1.5)
    _ax.set_xlabel("Time Step (Validation Horizon)")
    _ax.set_ylabel("Streamflow / Gauge Level")
    _ax.set_title(title, fontsize=12, fontweight="bold")
    _ax.legend(loc="upper right")
    _ax.grid(True, alpha=0.3)
    
    if ax is None:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()


def plot_scatter_comparison(results: dict, title: str = "Observed vs Predicted Scatter Plot",
                            save_path: str = None) -> None:
    """
    Plots a scatter plot comparing observed vs predicted values for multiple regression models.
    """
    plt.figure(figsize=(7, 6))
    
    for label, (y_true, y_pred) in results.items():
        y_t = y_true.values if hasattr(y_true, "values") else y_true
        y_p = y_pred.values if hasattr(y_pred, "values") else y_pred
        
        plt.scatter(y_t, y_p, alpha=0.5, s=20, label=f"{label}")
        
        min_val = min(y_t.min(), y_p.min())
        max_val = max(y_t.max(), y_p.max())
        plt.plot([min_val, max_val], [min_val, max_val], "k--", alpha=0.4, 
                 label="1:1 Perfect Fit" if label == list(results.keys())[0] else "")
        
    plt.xlabel("Observed Streamflow / Level")
    plt.ylabel("Predicted Streamflow (+48h)")
    plt.title(title, fontsize=12, fontweight="bold")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_metrics_bar(metrics_df: pd.DataFrame, title: str = "Model Comparison: R² and NSE Scores",
                     save_path: str = None) -> None:
    """
    Bar chart comparing R2 and NSE metrics across different models.
    """
    metric_cols = ["r2", "nse"]
    models = metrics_df["model"].unique()
    x = np.arange(len(metric_cols))
    width = 0.8 / len(models)

    plt.figure(figsize=(7, 4.5))
    for i, model in enumerate(models):
        vals = metrics_df[metrics_df["model"] == model][metric_cols].values.flatten()
        plt.bar(x + i * width, vals, width, label=model, alpha=0.85)
    plt.xticks(x + width * (len(models) - 1) / 2, ["R² Score", "NSE Score"])
    plt.ylim(min(0, metrics_df["r2"].min() - 0.1), 1.05)
    plt.ylabel("Score")
    plt.title(title, fontsize=12, fontweight="bold")
    plt.legend()
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ── Temporal Split ─────────────────────────────────────────────────────────────

def temporal_train_test_split(df: pd.DataFrame,
                               X: pd.DataFrame,
                               y: pd.Series,
                               train_end_year: int = None,
                               train_ratio: float = 0.8):
    """
    Split on chronological sequence to prevent temporal lookahead leakage.
    If 'year' column is present and train_end_year is provided, splits on year;
    otherwise, uses chronological sequential split (e.g. 80% train, 20% validation).
    Returns raw and RobustScaler scaled sets.
    """
    if "year" in df.columns and train_end_year is not None:
        tr_mask = df["year"] <= train_end_year
        te_mask = df["year"] > train_end_year
        X_train = X.loc[tr_mask].reset_index(drop=True)
        y_train = y.loc[tr_mask].reset_index(drop=True)
        X_test  = X.loc[te_mask].reset_index(drop=True)
        y_test  = y.loc[te_mask].reset_index(drop=True)
    else:
        split_idx = int(len(df) * train_ratio)
        X_train = X.iloc[:split_idx].reset_index(drop=True)
        y_train = y.iloc[:split_idx].reset_index(drop=True)
        X_test  = X.iloc[split_idx:].reset_index(drop=True)
        y_test  = y.iloc[split_idx:].reset_index(drop=True)

    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print(f"[split] Train: {len(X_train):,} samples (Mean target: {y_train.mean():.2f})")
    print(f"[split] Test  : {len(X_test):,} samples (Mean target: {y_test.mean():.2f})")

    return X_train, X_test, y_train, y_test, X_train_s, X_test_s, scaler


# ── Cross-Validation (K-Fold CV) ───────────────────────────────────────────────

def _fit_and_evaluate(model_fn, X_train, y_train, X_test, y_test):
    """Train a model (via callable) and return metrics dict."""
    scaler = RobustScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    
    y_tr = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()
    y_te = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()
    
    model, preds = model_fn(X_tr_s, y_tr, X_te_s)
    
    rmse = np.sqrt(mean_squared_error(y_te, preds))
    r2 = r2_score(y_te, preds)
    nse = compute_nse(y_te, preds)
    
    return {
        "rmse": rmse,
        "r2": r2,
        "nse": nse,
        "accuracy": r2,
        "precision": rmse,
        "recall": nse,
        "f1": r2,
        "roc_auc": nse
    }


def lobo_validation(df: pd.DataFrame,
                    X: pd.DataFrame,
                    y: pd.Series,
                    model_fn,
                    threshold: float = 0.10) -> pd.DataFrame:
    """
    Runs a 5-fold cross-validation on the dataset.
    """
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    records = []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(X, y), 1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]

        metrics = _fit_and_evaluate(model_fn, X_tr, y_tr, X_te, y_te)
        metrics["basin"] = f"Fold_{fold}"
        records.append(metrics)
        print(f"  [CV Fold {fold}] R2={metrics['r2']:.3f}, NSE={metrics['nse']:.3f}, RMSE={metrics['rmse']:.3f}")

    result_df = pd.DataFrame(records)
    print("\n[Cross-Validation] Mean metrics:")
    print(result_df[["rmse", "r2", "nse"]].mean())
    return result_df


def basin_grouped_kfold(df: pd.DataFrame,
                         X: pd.DataFrame,
                         y: pd.Series,
                         model_fn,
                         n_splits: int = 5,
                         threshold: float = 0.10) -> pd.DataFrame:
    """
    Runs K-Fold cross validation on the dataset.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    records = []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(X, y), 1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]

        metrics = _fit_and_evaluate(model_fn, X_tr, y_tr, X_te, y_te)
        metrics["fold"] = fold
        records.append(metrics)
        print(f"  [KFold Fold {fold}] R2={metrics['r2']:.3f}, NSE={metrics['nse']:.3f}")

    result_df = pd.DataFrame(records)
    print("\n[KFold] Mean metrics:")
    print(result_df[["rmse", "r2", "nse"]].mean())
    return result_df
