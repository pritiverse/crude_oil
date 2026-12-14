"""Unit, leakage-prevention, and FastAPI integration tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from fastapi import HTTPException
import pandas as pd

from main import PredictRequest, get_dashboard, health, load_models, predict_market_risk
from src.features import FEATURE_COLS, HORIZON, build_causal_features
from src.ingest import RAW_MARKET_PATH

RESULTS_PATH = Path("saved_models/pipeline_results.json")


class TestCrudeOilPipeline(unittest.TestCase):
    def test_no_future_leakage_in_features(self) -> None:
        """Perturbing future rows must not alter any causal feature at or before cutoff."""
        df_raw = pd.read_csv(RAW_MARKET_PATH, parse_dates=["date"]).head(400).copy()
        cutoff = 300
        feat_orig = build_causal_features(df_raw).iloc[: cutoff + 1][FEATURE_COLS]

        df_perturbed = df_raw.copy()
        df_perturbed.loc[cutoff + 1 :, "brent_usd"] *= 3.5
        df_perturbed.loc[cutoff + 1 :, "vix"] += 40.0
        feat_pert = build_causal_features(df_perturbed).iloc[: cutoff + 1][FEATURE_COLS]

        pd.testing.assert_frame_equal(feat_orig, feat_pert)

    def test_saved_results_and_embargo(self) -> None:
        """Verify pipeline_results.json exists and every fold respects the 5-day embargo."""
        self.assertTrue(RESULTS_PATH.exists(), "Run `python -m src.train` first")
        data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["walk_forward"]["embargo_days"], HORIZON)
        self.assertIn("gmm_diagnostics", data)
        self.assertIn("anomaly_proxy_eval", data)
        for fold in data["walk_forward"]["folds"]:
            self.assertLess(fold["train_end"], fold["test_start"])
            self.assertIn("har_rv_baseline", fold["volatility_forecast"])
            self.assertIn("logistic_calibrated", fold["tail_shock"])
            self.assertIn("logistic_balanced", fold["tail_shock"])

    def test_api_endpoints(self) -> None:
        """Verify FastAPI model loading, dashboard payload, and /api/predict modes."""
        load_models()
        h = health()
        self.assertEqual(h["status"], "online")

        dash = get_dashboard()
        self.assertIn("walk_forward_summary", dash)

        # Latest day
        body = predict_market_risk(PredictRequest())
        self.assertEqual(len(body["top_shap_drivers"]), 5)
        self.assertIn("fwd_5d_tail_shock_prob_xgb", body)
        self.assertGreaterEqual(body["fwd_5d_tail_shock_prob"], 0.0)
        self.assertLessEqual(body["fwd_5d_tail_shock_prob"], 1.0)

        # Historical crash date
        hist = predict_market_risk(PredictRequest(date="2020-04-20"))
        self.assertEqual(hist["date"], "2020-04-20")

        # Hypothetical stress scenario
        stress = predict_market_risk(PredictRequest(brent_usd=125.0, vix=45.0))
        self.assertEqual(stress["brent_usd"], 125.0)

        # Invalid date
        with self.assertRaises(HTTPException) as ctx:
            predict_market_risk(PredictRequest(date="1900-01-01"))
        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
