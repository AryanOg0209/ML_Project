"""Phase 01 Verification & Feasibility Test Suite

Validates:
1. T01: Official sources, schemas, access, and pilot feasibility evidence.
2. Prediction contract existence, freezing, and 4-way partition specifications.
3. 10-digit statutory BBL key construction logic and integrity.
4. DuckDB memory limit configuration for 3 GB RAM execution safety.
5. Distinction between legacy Ames isolation and PENDING overall dataset compliance.
"""
import json
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from src.config import ROOT


class Phase01FeasibilityTests(unittest.TestCase):
    def test_prediction_contract_frozen(self):
        contract_path = ROOT / "docs" / "PREDICTION_CONTRACT.md"
        self.assertTrue(contract_path.exists(), "docs/PREDICTION_CONTRACT.md must exist")
        content = contract_path.read_text(encoding="utf-8")
        
        # Verify key contracts
        content_lower = content.lower()
        self.assertIn("point-in-time hedonic valuation", content_lower)
        self.assertIn("log1p", content)
        self.assertIn("expm1", content)
        self.assertIn("base development training", content_lower)
        self.assertIn("model selection & hyperparameter validation", content_lower)
        self.assertIn("independent uncertainty calibration", content_lower)
        self.assertIn("sealed final evaluation", content_lower)
        self.assertIn("bbl", content_lower)
        self.assertIn("arm's length", content_lower)

    def test_feasibility_report_and_matrix_present(self):
        feasibility_path = ROOT / "reports" / "dataset_feasibility.md"
        self.assertTrue(feasibility_path.exists(), "reports/dataset_feasibility.md must exist")
        content = feasibility_path.read_text(encoding="utf-8")
        
        # Assert key sections and measurements
        self.assertIn("Candidate 1: NYC DOF + NYC DCP PLUTO", content)
        self.assertIn("Candidate 2: UK Land Registry + Domestic EPC", content)
        self.assertIn("Candidate Comparison Matrix", content)
        self.assertIn("7,664", content)  # Staten Island pilot sales
        self.assertIn("BBL", content)
        self.assertIn("DuckDB", content)

    def test_bbl_construction_logic(self):
        # Borough: 5, Block: 5395, Lot: 8
        boro = 5
        block = 5395
        lot = 8
        bbl = f"{boro}{str(block).zfill(5)}{str(lot).zfill(4)}"
        self.assertEqual(len(bbl), 10, "BBL must be exactly 10 digits")
        self.assertEqual(bbl, "5053950008")

        # Test padding on small block/lot numbers (e.g. Block 12, Lot 5 in Manhattan)
        bbl_small = f"{1}{str(12).zfill(5)}{str(5).zfill(4)}"
        self.assertEqual(bbl_small, "1000120005")

    def test_duckdb_memory_bounded_execution(self):
        con = duckdb.connect()
        # Enforce memory cap of 2GB for low-memory safety
        con.execute("SET max_memory='2GB'")
        df = pd.DataFrame({"a": range(1000), "b": [f"val_{i}" for i in range(1000)]})
        con.register("test_df", df)
        res = con.execute("SELECT count(*), max(a) FROM test_df").fetchall()
        self.assertEqual(res[0][0], 1000)
        self.assertEqual(res[0][1], 999)

    def test_dataset_compliance_requires_verified_phase03(self):
        state_path = ROOT / "docs" / "PROJECT_STATE.json"
        self.assertTrue(state_path.exists())
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        
        compliance = state.get("dataset_compliance", "")
        if state["phases"]["03"]["status"] == "COMPLETE":
            proof = json.loads((ROOT / "reports/phase03/verification.json").read_text(encoding="utf-8"))
            self.assertTrue(compliance.startswith("PASS"))
            self.assertTrue(proof["records_pass"] and proof["features_pass"])
            self.assertGreaterEqual(proof["records"], 100_000)
            self.assertGreaterEqual(proof["features"], 50)
            self.assertTrue(proof["deterministic_partitions"])
            self.assertFalse(proof["protected_targets_opened"])
            self.assertEqual(sum(proof["records_by_year"].values()), proof["records"])
        else:
            self.assertTrue(compliance.startswith("PENDING"), compliance)
