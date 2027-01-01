# Enhanced streamflow model — synthetic demonstration

**Research and software demo only.** The 800 labeled rows and 160 inference rows in
`demo_data/` are fully synthetic. Station names and lag columns match the original
repository's input schema, but the flows do not represent measurements at those
stations. They are simulated in fictional discharge units. Do not interpret
synthetic benchmark scores as field accuracy, flood risk, or operational advice.

The original thesis pipeline remains available (`run_pipeline.py`, `src/models.py`
and the notebook). The new path is deliberately separate.

## Reproduce the end-to-end demo

Use Python 3.11+ with the pinned runtime dependencies:

```bash
python -m pip install -r requirements-enhanced.txt
python generate_demo_data.py --rows 800
python train_enhanced.py --train demo_data/synthetic_train.csv --time-column timestamp --particles 4 --iterations 3 --artifact models/demo_forecast.pkl --report results/demo_metrics.json
python predict_enhanced.py --input demo_data/synthetic_inference.csv --artifact models/demo_forecast.pkl --output results/demo_predictions.csv
python -m unittest discover -s tests -v
```

The generator creates six-hour issue timestamps, eight gauges with correlated
rainfall response, station-specific delays, seasonal variations, noise and missing
readings. The target is the simulated outlet discharge exactly 48 hours after issue
time. The inference CSV contains the final 20% of the generated series with labels
removed. The training script independently holds that portion out.

## Improvements

- Explicit list of 64 observed input columns; all future labels excluded.
- Row-independent imputation and training-only medians; missing sensor flags and
  rate-of-rise features. No clipping away of unusually high river readings.
- One fitted preprocessing/model pipeline reused at inference. No whole-test-set
  statistics or global scaling before the split.
- Verified timestamps (or an explicit, documented row-order and cadence assumption).
  Development, tuning and final holdout are separate, with a 108-hour embargo on
  both boundaries (48-hour target plus 60-hour maximum feature lag).
- Seeded PSO for SVR, alongside standalone SVR, BPNN, Random Forest,
  histogram gradient boosting and persistence (current outlet discharge).
- Select the champion by tuning RMSE before the independent holdout, then refit on
  eligible development rows. Report RMSE, MAE, R², NSE and error on high-flow
  observations, rather than calling a regression score classification accuracy.
- The serialized artifact records data origin, model selection, feature schema,
  metrics and package version. A synthetic model refuses unmarked inputs.

## Replace demo data with the actual dataset

The repo contains an unlabeled, 2,282-row `test.csv`, but not `data/train.csv`, a
trained artifact, or timestamp documentation. The old notebook describes an
incompatible Barak Basin monthly dataset. Do not substitute that notebook's
metrics or assume monotonically increasing IDs establish chronology.

Provide the original labeled CSV, including `CHSI2_48H__0`, the 64 observed
columns and issue timestamps (or verified order and cadence). Confirm source,
units and sensor definitions. Run:

```bash
python train_enhanced.py --train data/train.csv --time-column timestamp
python predict_enhanced.py --input test.csv
```

If the source actually guarantees chronologically ordered, uniformly spaced rows
but no timestamps exist, use `--assume-chronological-rows --row-interval-hours N`
with the documented cadence. Never use that flag merely to make an unordered
dataset run. If the data is shuffled and timestamps are not recoverable, a reliable
time-held-out generalization claim cannot be made.

Model artifacts and output reports stay local and ignored by Git. Load only trusted
joblib artifacts. Do not deploy this as a public safety or evacuation warning
system; authentic hydrological validation and operational monitoring are required.
