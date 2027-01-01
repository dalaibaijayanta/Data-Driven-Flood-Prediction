import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from generate_demo_data import make_demo
from predict_enhanced import predict
from src.forecasting import RAW_COLUMNS, TARGET, StationFeatures, chronological_data, split_windows
from train_enhanced import train


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = make_demo(240, seed=12)
        cls.artifact = train(cls.demo, time_column="timestamp", particles=2, iterations=1)

    def test_synthetic_schema_and_reproducibility(self):
        pd.testing.assert_frame_equal(self.demo, make_demo(240, seed=12))
        self.assertEqual(set(RAW_COLUMNS), set(self.demo.columns) - {"id", "timestamp", "data_origin", TARGET})
        self.assertEqual(self.demo["data_origin"].unique().tolist(), ["synthetic_demo"])
        self.assertFalse(self.demo[TARGET].isna().any())

    def test_split_purges_lags_and_label_horizon(self):
        _, times = chronological_data(self.demo, time_column="timestamp")
        fit, tune, hold = split_windows(times)
        self.assertGreater((times.iloc[tune[0]] - times.iloc[fit[-1]]).total_seconds()/3600, 108)
        self.assertGreater((times.iloc[hold[0]] - times.iloc[tune[-1]]).total_seconds()/3600, 108)

    def test_no_unverified_chronology(self):
        with self.assertRaisesRegex(ValueError, "verified issue timestamps"):
            chronological_data(self.demo.drop(columns=["timestamp"]))

    def test_training_only_imputation_and_batch_invariance(self):
        features = StationFeatures().fit(self.demo.iloc[:100])
        row = self.demo.iloc[[110]].copy()
        row.loc[:, "CHSI2__0"] = np.nan
        other = self.demo.iloc[[111]].copy()
        other.loc[:, "CHSI2__0"] = 1e9
        first = features.transform(row)
        together = features.transform(pd.concat([row, other]))
        np.testing.assert_allclose(first[0], together[0])
        self.assertTrue(np.isfinite(first).all())

    def test_future_label_never_a_feature(self):
        features = StationFeatures().fit(self.demo.iloc[:100])
        a = self.demo.iloc[100:105]
        b = a.copy()
        b[TARGET] = 999999
        b["NASI2_48H__0"] = 888888
        np.testing.assert_allclose(features.transform(a), features.transform(b))

    def test_artifact_roundtrip_and_live_guard(self):
        hold = self.demo.iloc[-20:].drop(columns=[TARGET])
        expected = predict(self.artifact, hold)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trusted.pkl"
            joblib.dump(self.artifact, path)
            actual = predict(joblib.load(path), hold)
        pd.testing.assert_frame_equal(expected, actual)
        self.assertTrue((actual[f"predicted_{TARGET}"] >= 0).all())
        self.assertEqual(actual["model_training_data_kind"].unique().tolist(), ["synthetic_demo"])
        with self.assertRaisesRegex(ValueError, "synthetic demo model"):
            predict(self.artifact, hold.drop(columns=["data_origin"]))

    def test_no_labels_no_training(self):
        with self.assertRaisesRegex(ValueError, "Labeled training data"):
            train(self.demo.drop(columns=[TARGET]), time_column="timestamp")

    def test_report_serializable_with_unseen_metrics(self):
        meta = self.artifact["metadata"]
        self.assertIn(meta["champion"], meta["tuning_metrics"])
        self.assertEqual(meta["training_data_kind"], "synthetic_demo")
        self.assertIn("persistence", meta["holdout_metrics"])
        json.dumps(meta, allow_nan=False)

    def test_repository_blind_csv_schema(self):
        df = pd.read_csv(Path(__file__).resolve().parents[1]/"test.csv")
        self.assertTrue(set(RAW_COLUMNS).issubset(df.columns))
        self.assertNotIn(TARGET, df)
        with self.assertRaisesRegex(ValueError, "Missing"):
            StationFeatures().fit(df.drop(columns=[RAW_COLUMNS[0]]))


if __name__ == "__main__":
    unittest.main()
