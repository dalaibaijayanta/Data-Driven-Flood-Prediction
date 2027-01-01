"""Generate predictions using the exact fitted training pipeline."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.forecasting import TARGET, predict_nonnegative


def predict(artifact, frame):
    meta = artifact["metadata"]
    if meta.get("artifact_schema") != 1 or meta.get("target") != TARGET:
        raise ValueError("Incompatible model artifact.")
    kind = meta.get("training_data_kind", "user_supplied_unverified")
    if kind == "synthetic_demo" and ("data_origin" not in frame or not frame["data_origin"].eq("synthetic_demo").all()):
        raise ValueError("A synthetic demo model may only predict explicitly labeled synthetic rows.")
    return pd.DataFrame({
        "id": frame["id"] if "id" in frame else np.arange(len(frame)),
        "model_training_data_kind": kind,
        f"predicted_{TARGET}": predict_nonnegative(artifact["model"], frame),
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="test.csv")
    p.add_argument("--artifact", default="models/enhanced_forecast.pkl",
                   help="Trusted model file created by train_enhanced.py; joblib is unsafe for untrusted files.")
    p.add_argument("--output", default="results/enhanced_predictions.csv")
    args = p.parse_args()
    if not Path(args.artifact).is_file():
        p.error("Trained model missing. Run train_enhanced.py with the original labeled data first.")
    result = predict(joblib.load(args.artifact), pd.read_csv(args.input))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} research predictions to {args.output}")


if __name__ == "__main__":
    main()
