"""Train and evaluate the enhanced model without changing the thesis pipeline."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn

from src.forecasting import (
    TARGET, RAW_COLUMNS, DEFAULT_GAP_HOURS, chronological_data, split_windows,
    model_candidates, predict_nonnegative, regression_metrics, tune_pso, validate_inputs,
)


def train(frame, *, time_column=None, assume_chronological=False, row_interval_hours=None,
          gap_hours=DEFAULT_GAP_HOURS, seed=42, particles=6, iterations=5):
    origins = set(frame["data_origin"].dropna().astype(str)) if "data_origin" in frame else set()
    if "synthetic_demo" in origins and (origins != {"synthetic_demo"} or frame["data_origin"].isna().any()):
        raise ValueError("Do not mix synthetic and historical training data.")
    data_kind = "synthetic_demo" if origins == {"synthetic_demo"} else "user_supplied_unverified"
    df, times = chronological_data(frame, time_column=time_column,
                                  assume_chronological=assume_chronological,
                                  row_interval_hours=row_interval_hours)
    if TARGET not in df:
        raise ValueError(f"Labeled training data requires {TARGET}; the repository's test.csv is unlabeled.")
    y_raw = pd.to_numeric(df[TARGET], errors="raise").astype(float)
    valid = np.isfinite(y_raw) & (y_raw >= 0)
    # Never impute labels. Retain original issue times of the measured targets.
    X = validate_inputs(df.loc[valid]).reset_index(drop=True)
    y = y_raw.loc[valid].reset_index(drop=True)
    times = times.loc[valid].reset_index(drop=True)
    fit, tune, hold = split_windows(times, gap_hours)
    Xf, yf, Xt, yt = X.iloc[fit], y.iloc[fit], X.iloc[tune], y.iloc[tune]
    params, _ = tune_pso(Xf, yf, Xt, yt, seed=seed, particles=particles, iterations=iterations)
    tuning = {}
    for name, candidate in model_candidates(seed, params).items():
        candidate.fit(Xf, yf)
        tuning[name] = regression_metrics(yt, predict_nonnegative(candidate, Xt), yf.quantile(.9))
    champion = min(tuning, key=lambda name: tuning[name]["rmse"])
    # Refit using the entire pre-holdout region with the same embargo.
    cutoff = times.iloc[hold[0]] - pd.Timedelta(hours=gap_hours)
    dev = np.flatnonzero((times < cutoff).to_numpy())
    Xd, yd, Xh, yh = X.iloc[dev], y.iloc[dev], X.iloc[hold], y.iloc[hold]
    peak = float(yd.quantile(.9))
    holdout = {}
    models = model_candidates(seed, params)
    for name, candidate in models.items():
        candidate.fit(Xd, yd)
        holdout[name] = regression_metrics(yh, predict_nonnegative(candidate, Xh), peak)
    metadata = {
        "artifact_schema": 1, "target": TARGET, "horizon_hours": 48,
        "training_data_kind": data_kind,
        "units": "dataset units (confirm discharge units from source)",
        "selected_on": "tuning_rmse", "champion": champion,
        "seed": seed, "pso_parameters": params, "gap_hours": gap_hours,
        "time_order": "verified_timestamp_column" if time_column else "user_asserted_regular_rows",
        "counts": {"fit": len(fit), "tune": len(tune), "development": len(dev),
                   "holdout": len(hold), "dropped_invalid_labels": int((~valid).sum())},
        "holdout_start": str(times.iloc[hold[0]]) if time_column else None,
        "peak_threshold": peak,
        "tuning_metrics": tuning, "holdout_metrics": holdout,
        "raw_columns": list(RAW_COLUMNS), "sklearn_version": sklearn.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "warning": "Synthetic demonstration only; scores do not establish real-world accuracy." if data_kind == "synthetic_demo" else "Research model only; not an official flood warning or verified live forecast.",
    }
    return {"model": models[champion], "metadata": metadata}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--time-column", help="Actual forecast issue timestamp column")
    p.add_argument("--assume-chronological-rows", action="store_true",
                   help="Only if source confirms CSV row order is chronological")
    p.add_argument("--row-interval-hours", type=float)
    p.add_argument("--gap-hours", type=float, default=DEFAULT_GAP_HOURS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--particles", type=int, default=6)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--artifact", default="models/enhanced_forecast.pkl")
    p.add_argument("--report", default="results/enhanced_metrics.json")
    args = p.parse_args()
    path = Path(args.train)
    if not path.is_file():
        p.error(f"Training CSV missing: {path}. Obtain the original labeled dataset and its timestamp/cadence documentation.")
    artifact = train(pd.read_csv(path), time_column=args.time_column,
                     assume_chronological=args.assume_chronological_rows,
                     row_interval_hours=args.row_interval_hours, gap_hours=args.gap_hours,
                     seed=args.seed, particles=args.particles, iterations=args.iterations)
    for filename in [args.artifact, args.report]:
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.artifact)
    Path(args.report).write_text(json.dumps(artifact["metadata"], indent=2, allow_nan=False))
    print(json.dumps(artifact["metadata"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
