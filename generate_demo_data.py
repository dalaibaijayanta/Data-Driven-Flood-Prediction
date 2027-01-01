"""Generate reproducible, explicitly synthetic multi-station river telemetry."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.forecasting import STATIONS, LAGS, RAW_COLUMNS, TARGET

ORIGIN = "synthetic_demo"


def make_demo(n_rows=1200, seed=42):
    if n_rows < 150:
        raise ValueError("At least 150 rows are needed for a meaningful time-split demo.")
    rng = np.random.default_rng(seed)
    n = n_rows + 18  # 10 lag slots before, 8 future forecast slots after
    t = np.arange(n, dtype=float)
    # Fictional rainfall pulse/river response. Different response delays and
    # amplitudes create meaningful correlations and rising/falling flood waves.
    rain = np.zeros(n)
    for start in rng.integers(0, n, size=max(12, n // 34)):
        duration = int(rng.integers(3, 15))
        amplitude = float(rng.lognormal(2.4, .65))
        pulse = amplitude * np.exp(-np.arange(duration) / 4)
        end = min(n, start + duration)
        rain[start:end] += pulse[:end-start]
    basin = np.convolve(rain, np.exp(-np.arange(36) / 8), mode="full")[:n]
    periods = 2 * np.pi * t / (365 * 4)
    flows = {}
    for i, station in enumerate(STATIONS):
        delay = [8, 1, 5, 3, 6, 2, 4, 0][i]
        signal = np.roll(basin, delay)
        signal[:delay] = 0
        base = [100, 4, 90, 53, 41, 17, 45, 32][i]
        gain = [1.8, .09, 1.3, .7, .6, .3, .55, .4][i]
        seasonal = base * (.08 * np.sin(periods + i / 5) + .025 * np.sin(2 * np.pi * t / 28))
        local = rng.normal(0, max(.05, base * .012), size=n)
        flows[station] = np.maximum(.01, base + seasonal + gain * signal + local)
    issue = np.arange(10, n - 8)
    rows = {"id": np.arange(len(issue)),
            "timestamp": pd.date_range("2023-01-01", periods=len(issue), freq="6h", tz="UTC"),
            "data_origin": ORIGIN}
    for lag in LAGS:
        for station in STATIONS:
            values = flows[station][issue + int(lag) // 6].copy()
            values[rng.random(len(values)) < .012] = np.nan
            rows[f"{station}__{lag}"] = np.round(values, 3)
    rows[TARGET] = np.round(flows["CHSI2"][issue + 8], 3)
    return pd.DataFrame(rows, columns=["id", "timestamp", "data_origin", *RAW_COLUMNS, TARGET])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="demo_data")
    args = p.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    df = make_demo(args.rows, args.seed)
    # The final 20% is for the model's independent holdout. The separate demo
    # inference file omits labels but uses only those same holdout rows.
    df.to_csv(output / "synthetic_train.csv", index=False)
    df.iloc[int(len(df)*.8):].drop(columns=[TARGET]).to_csv(output / "synthetic_inference.csv", index=False)
    print(f"Generated {len(df)} synthetic labeled rows and {len(df)-int(len(df)*.8)} demo inference rows.")
    print("Fictional data only; never use as evidence of real hydrological forecasting accuracy.")


if __name__ == "__main__":
    main()
