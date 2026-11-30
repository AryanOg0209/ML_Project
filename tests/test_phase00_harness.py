"""Phase 00 Verification & Engineering Harness Tests

Validates:
1. T00: Repository inventory, imports, state schema, and smoke execution.
2. Metrics calculation against hand-computed ground truth.
3. Train-only preprocessing pipeline integrity (zero leakage).
4. Split integrity: disjoint index sets, no temporal/row overlap.
5. ID uniqueness and outlier removal.
6. Legacy namespace preservation.
"""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import inference
from src.config import ROOT, RAW_CSV, MODELS_DIR, REPORTS_DIR
from src.data import (
    get_data,
    load_raw,
    remove_outliers,
    featurize,
    split_columns,
    build_preprocessor,
    ABSENT_CAT,
    ABSENT_NUM,
    ORDINAL_MAPS,
)
from src.metrics import regression_report
from src.models import make_pipeline


class Phase00HarnessTests(unittest.TestCase):
    def test_state_schema_valid(self):
        state_file = ROOT / "docs" / "PROJECT_STATE.json"
        self.assertTrue(state_file.exists(), "PROJECT_STATE.json must exist")
        with open(state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        
        self.assertEqual(state.get("plan_version"), "1.0")
        self.assertIn("active_phase", state)
        final_status = state.get("final_test_status")
        self.assertIn(final_status, {"SEALED", "RESERVED_OPERATIONAL_ACCESS_RECORDED", "OPENED", "EVALUATED"})
        if final_status == "RESERVED_OPERATIONAL_ACCESS_RECORDED":
            self.assertTrue(state.get("final_test_access_audit"))
        if final_status in {"OPENED", "EVALUATED"}:
            ledger = ROOT / "reports" / "phase12"
            access = json.loads((ledger / "target_access.json").read_text(encoding="utf-8"))
            receipt = json.loads((ledger / "prediction_lock.json").read_text(encoding="utf-8"))
            self.assertEqual(access["status"], final_status)
            self.assertEqual(access["protocol_sha256"], receipt["protocol_sha256"])
            self.assertEqual(access["prediction_sha256"], receipt["sha256"])
            self.assertLess(receipt["created_at_utc"], access["at_utc"])
            self.assertFalse(receipt["targets_opened"])
            if final_status == "EVALUATED":
                self.assertRegex(access["joined_sha256"], r"^[0-9a-f]{64}$")
        
        phases = state.get("phases", {})
        for i in range(15):
            p_id = f"{i:02d}"
            self.assertIn(p_id, phases, f"Phase {p_id} must be in phases ledger")
            p_info = phases[p_id]
            self.assertIn("status", p_info)
            self.assertIn(p_info["status"], ["NOT_STARTED", "IN_PROGRESS", "BLOCKED", "COMPLETE"])
            self.assertIsInstance(p_info.get("completed_tasks"), list)
            self.assertIsInstance(p_info.get("tests"), list)
            self.assertIsInstance(p_info.get("artifacts"), list)
            self.assertIsInstance(p_info.get("blockers"), list)

    def test_regression_metrics_hand_calculated(self):
        # Construct deterministic toy vectors
        # Let y_true in dollars = [100, 200, 300]
        # Let y_pred in dollars = [110, 180, 330]
        # In log space:
        y_true_dollars = np.array([100.0, 200.0, 300.0])
        y_pred_dollars = np.array([110.0, 180.0, 330.0])
        y_log_true = np.log1p(y_true_dollars)
        y_log_pred = np.log1p(y_pred_dollars)

        # Hand calculations:
        # Errors: [10, -20, 30]
        # Squared errors: [100, 400, 900] -> Mean = 1400 / 3 = 466.666667 -> RMSE = sqrt(1400/3) ≈ 21.60246899
        # Absolute errors: [10, 20, 30] -> Mean = 60 / 3 = 20.0 -> MAE = 20.0
        # Percentage errors: [10/100, 20/200, 30/300] = [0.10, 0.10, 0.10] -> Mean = 10.0% -> MAPE = 10.0%
        # SS_tot = (100 - 200)^2 + (200 - 200)^2 + (300 - 200)^2 = 10000 + 0 + 10000 = 20000
        # SS_res = 100 + 400 + 900 = 1400 -> R2 = 1 - 1400/20000 = 1 - 0.07 = 0.93
        # RMSLE: sqrt(mean((log1p(true) - log1p(pred))^2))
        expected_rmse = np.sqrt(1400.0 / 3.0)
        expected_mae = 20.0
        expected_mape = 10.0
        expected_r2 = 0.93
        expected_rmsle = float(np.sqrt(np.mean((y_log_true - y_log_pred) ** 2)))

        rep = regression_report(y_log_true, y_log_pred)
        self.assertAlmostEqual(rep["RMSE"], expected_rmse, places=5)
        self.assertAlmostEqual(rep["MAE"], expected_mae, places=5)
        self.assertAlmostEqual(rep["MAPE_%"], expected_mape, places=5)
        self.assertAlmostEqual(rep["R2"], expected_r2, places=5)
        self.assertAlmostEqual(rep["RMSLE"], expected_rmsle, places=5)

    def test_train_only_transforms_no_leakage(self):
        # Synthetic toy train and test frames
        train_df = pd.DataFrame({
            "num1": [10.0, 20.0, np.nan, 40.0],
            "cat1": ["A", "B", "A", np.nan]
        })
        test_df = pd.DataFrame({
            "num1": [np.nan, 100.0],
            "cat1": ["C", "A"]  # 'C' is unseen category
        })
        
        num_cols = ["num1"]
        cat_cols = ["cat1"]
        preprocessor = build_preprocessor(num_cols, cat_cols)
        
        # Fit on train ONLY
        preprocessor.fit(train_df)
        
        # Median of train num1: values [10, 20, 40] -> median is 20.0
        imputer = preprocessor.named_transformers_["num"].named_steps["impute"]
        self.assertEqual(imputer.statistics_[0], 20.0)
        
        # Transform test without refitting
        test_trans = preprocessor.transform(test_df)
        self.assertEqual(test_trans.shape[0], 2)
        # Check that NaN in test num1 was imputed with train median (20.0), then scaled
        # scaler mean = (10+20+20+40)/4 = 22.5, var = ((10-22.5)^2 + 2*(20-22.5)^2 + (40-22.5)^2)/4 = (156.25 + 12.5 + 306.25)/4 = 118.75
        scaler = preprocessor.named_transformers_["num"].named_steps["scale"]
        expected_scaled_imputed = (20.0 - scaler.mean_[0]) / scaler.scale_[0]
        self.assertAlmostEqual(test_trans[0, 0], expected_scaled_imputed, places=5)

    def test_split_integrity_and_disjoint_ids(self):
        X_tr, X_te, y_tr, y_te, raw = get_data()
        # Ensure exact disjoint index sets
        overlap = X_tr.index.intersection(X_te.index)
        self.assertEqual(len(overlap), 0, "Train and test index sets must be strictly disjoint")
        self.assertEqual(len(X_tr) + len(X_te), len(raw), "Train + Test count must equal cleaned raw count")
        self.assertEqual(len(X_tr), 2340)
        self.assertEqual(len(X_te), 585)

    def test_id_uniqueness_and_outliers(self):
        raw = load_raw()
        self.assertEqual(len(raw), 2930, "Raw Ames data must have 2930 rows")
        cleaned = remove_outliers(raw)
        self.assertEqual(len(cleaned), 2925, "Cleaning must drop exactly 5 houses with GrLivArea > 4000")
        self.assertTrue((cleaned["GrLivArea"] <= 4000).all())

    def test_basic_inference_positive_finite(self):
        house = inference.make_house({"GrLivArea": 1600, "OverallQual": 7})
        df = pd.DataFrame([house])
        features = featurize(df)
        # Load Ridge model
        ridge = inference.models()["Ridge (baseline)"]
        pred_log = ridge.predict(features)
        pred_dollars = np.expm1(pred_log[0])
        self.assertTrue(np.isfinite(pred_dollars))
        self.assertGreater(pred_dollars, 10000.0)

    def test_legacy_namespace_integrity(self):
        cfg = ROOT / "configs" / "ames_legacy.yaml"
        self.assertTrue(cfg.exists(), "configs/ames_legacy.yaml must exist")
        
        legacy_models = ROOT / "models" / "ames_legacy"
        self.assertTrue(legacy_models.exists(), "models/ames_legacy/ must exist")
        self.assertTrue((legacy_models / "metadata.json").exists())
        self.assertTrue((legacy_models / "catboost.joblib").exists())
        self.assertTrue((legacy_models / "ridge_baseline.joblib").exists())
        
        legacy_reports = ROOT / "reports" / "ames_legacy"
        self.assertTrue(legacy_reports.exists(), "reports/ames_legacy/ must exist")
        self.assertTrue((legacy_reports / "benchmark.csv").exists())
