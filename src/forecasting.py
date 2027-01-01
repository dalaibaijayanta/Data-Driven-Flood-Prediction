"""Leakage-aware, reproducible 48-hour streamflow forecasting.

The inputs are one observed 60-hour lag window for each of eight stations.
All fitted transformations belong to the model pipeline; no future labels
or neighbouring rows are needed at prediction time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.utils.validation import check_is_fitted

from .feature_engineering import STATIONS, LAGS, create_temporal_features, create_spatial_features

RAW_COLUMNS = tuple(f"{s}__{lag}" for lag in LAGS for s in STATIONS)
TARGET = "CHSI2_48H__0"
HORIZON_HOURS = 48
MAX_LAG_HOURS = 60
DEFAULT_GAP_HOURS = HORIZON_HOURS + MAX_LAG_HOURS


def validate_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Forecast inputs must be a pandas DataFrame with named station columns.")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names are not supported.")
    missing = sorted(set(RAW_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing {len(missing)} station/lag columns: {', '.join(missing)}")
    clean = frame.loc[:, list(RAW_COLUMNS)].apply(pd.to_numeric, errors="raise").astype(float)
    # Nonphysical or nonfinite readings are missing, NOT clipped into a flood crest.
    return clean.where(np.isfinite(clean) & (clean >= 0))


class StationFeatures(TransformerMixin, BaseEstimator):
    """Fit medians on training windows only; transform each row independently."""
    def fit(self, X, y=None):
        raw = validate_inputs(X)
        if raw.isna().all(axis=0).any():
            absent = raw.columns[raw.isna().all(axis=0)].tolist()
            raise ValueError(f"No valid training measurements for: {', '.join(absent)}")
        self.imputer_ = SimpleImputer(strategy="median")
        self.imputer_.fit(raw)
        return self

    def transform(self, X):
        check_is_fitted(self, "imputer_")
        raw = validate_inputs(X)
        filled = pd.DataFrame(self.imputer_.transform(raw), columns=RAW_COLUMNS, index=raw.index)
        engineered = create_spatial_features(create_temporal_features(filled))
        # Indicators reveal sensor gaps to the model, instead of concealing them.
        for station in STATIONS:
            cols = [f"{station}__{lag}" for lag in LAGS]
            engineered[f"{station}_missing_count"] = raw[cols].isna().sum(axis=1)
            engineered[f"{station}_rise_per_hour_12h"] = (filled[f"{station}__0"] - filled[f"{station}__-12"]) / 12
            engineered[f"{station}_rise_per_hour_60h"] = (filled[f"{station}__0"] - filled[f"{station}__-60"]) / 60
        return engineered.to_numpy(dtype=float)


class PersistenceRegressor(RegressorMixin, BaseEstimator):
    """Transparent baseline: assume the current outlet discharge persists for 48h."""
    def fit(self, X, y):
        current = validate_inputs(X)["CHSI2__0"]
        if current.isna().all():
            raise ValueError("No valid current outlet discharge in training.")
        self.median_ = float(current.median())
        return self

    def predict(self, X):
        check_is_fitted(self, "median_")
        return validate_inputs(X)["CHSI2__0"].fillna(self.median_).to_numpy()


def model_candidates(seed=42, svr_params=None):
    svr_params = svr_params or dict(C=10.0, gamma=0.01, epsilon=0.1)
    def pipeline(regressor, scale=False):
        steps = [("features", StationFeatures())]
        if scale:
            steps.append(("scaler", RobustScaler()))
        return Pipeline(steps + [("regressor", regressor)])
    # Normalize the target to make PSO bounds meaningful across discharge scales.
    def svr(**params):
        return pipeline(TransformedTargetRegressor(
            regressor=SVR(kernel="rbf", **params), transformer=RobustScaler()
        ), scale=True)
    return {
        "persistence": PersistenceRegressor(),
        "svr": svr(C=10, gamma=0.01, epsilon=0.1),
        "bpnn": pipeline(TransformedTargetRegressor(
            regressor=MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=350, random_state=seed),
            transformer=RobustScaler()), scale=True),
        "pso_svr": svr(**svr_params),
        "random_forest": pipeline(RandomForestRegressor(
            n_estimators=150, max_depth=14, min_samples_leaf=3,
            max_features=0.65, n_jobs=2, random_state=seed)),
        "hist_gradient_boosting": pipeline(HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.07, max_leaf_nodes=31,
            min_samples_leaf=15, random_state=seed, early_stopping=False)),
    }


def predict_nonnegative(model, X):
    prediction = np.asarray(model.predict(X), dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError("Model returned non-finite predictions.")
    return np.maximum(prediction, 0.0)


def regression_metrics(y, pred, peak_threshold):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    peak = y >= peak_threshold
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    denom = float(np.sum((y - y.mean()) ** 2))
    return {
        "rmse": rmse, "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)) if len(y) > 1 and denom else None,
        "nse": float(1 - np.sum((y - pred) ** 2) / denom) if denom else None,
        "peak_rmse": float(np.sqrt(mean_squared_error(y[peak], pred[peak]))) if peak.any() else None,
        "peak_rows": int(peak.sum()),
    }


def chronological_data(frame, *, time_column=None, assume_chronological=False, row_interval_hours=None):
    """Return sorted data and issue times, with no silent assumption about CSV order."""
    if time_column:
        if time_column not in frame:
            raise ValueError(f"Timestamp column not found: {time_column}")
        times = pd.to_datetime(frame[time_column], utc=True, errors="raise")
        if times.isna().any() or times.duplicated().any():
            raise ValueError("Issue timestamps must be present and unique.")
        idx = np.argsort(times.to_numpy(), kind="stable")
        result = frame.iloc[idx].reset_index(drop=True)
        times = times.iloc[idx].reset_index(drop=True)
    else:
        if not assume_chronological or not row_interval_hours or row_interval_hours <= 0:
            raise ValueError("Supply verified issue timestamps, or explicitly confirm chronological rows and their interval.")
        result = frame.reset_index(drop=True)
        times = pd.Series(pd.date_range("2000-01-01", periods=len(result),
                                       freq=pd.Timedelta(hours=row_interval_hours), tz="UTC"))
    return result, times


def split_windows(times, gap_hours=DEFAULT_GAP_HOURS):
    """60% fit / 20% tuning / 20% final holdout, purging the boundaries.

    The default 108h embargo accounts for both the 48h future label and the
    longest 60h input lag. The final holdout is never used for model selection.
    """
    if gap_hours < DEFAULT_GAP_HOURS:
        raise ValueError(f"The boundary embargo must cover at least {DEFAULT_GAP_HOURS} hours.")
    n = len(times)
    a, b = int(n * .6), int(n * .8)
    if n < 20 or not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError("Need at least 20 strictly ordered observations.")
    gap = pd.Timedelta(hours=gap_hours)
    fit = np.flatnonzero((times < times.iloc[a] - gap).to_numpy())
    tune = np.flatnonzero(((times >= times.iloc[a]) & (times < times.iloc[b] - gap)).to_numpy())
    hold = np.arange(b, n)
    if min(len(fit), len(tune), len(hold)) < 10:
        raise ValueError("Too few observations after the embargo; obtain a longer time series.")
    return fit, tune, hold


def tune_pso(X_fit, y_fit, X_tune, y_tune, *, seed=42, particles=6, iterations=5):
    """Seeded PSO minimizes tuning RMSE with train-only feature preprocessing."""
    if particles < 2 or iterations < 1:
        raise ValueError("PSO needs at least two particles and one iteration.")
    rng = np.random.default_rng(seed)
    lo, hi = np.array([-1., -4., -3.]), np.array([3., -1., 0.])
    pos = rng.uniform(lo, hi, size=(particles, 3))
    velocity = np.zeros_like(pos)
    local_pos = pos.copy()
    local_score = np.full(particles, np.inf)
    best_pos, best_score = pos[0].copy(), np.inf
    def params(p):
        return dict(zip(("C", "gamma", "epsilon"), [float(10 ** v) for v in p]))
    for _ in range(iterations):
        for i, p in enumerate(pos):
            model = model_candidates(seed, params(p))["pso_svr"]
            model.fit(X_fit, y_fit)
            pred = predict_nonnegative(model, X_tune)
            loss = float(np.sqrt(mean_squared_error(y_tune, pred)))
            if loss < local_score[i]:
                local_score[i], local_pos[i] = loss, p.copy()
            if loss < best_score:
                best_score, best_pos = loss, p.copy()
        velocity = .7 * velocity + 1.5 * rng.random(pos.shape) * (local_pos - pos) + 1.5 * rng.random(pos.shape) * (best_pos - pos)
        pos = np.clip(pos + velocity, lo, hi)
    return params(best_pos), float(best_score)
