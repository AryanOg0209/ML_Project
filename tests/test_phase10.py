"""Phase 10 automated tests for T16, T17 & T18: Efficiency/Pareto, Robustness/OOD, and XAI/SHAP/PDP."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from src.portability import artifact_path, matches_digest
import pandas as pd
import pytest

from src.phase10_efficiency import ROOT, compute_pareto_frontier
from src.phase10_interpret import compute_feasible_pdp_ice_ale
from src.phase10_robustness import OODDetector, apply_perturbation, recompute_dependent_features


def test_t16_pareto_frontier_dominance_and_learning_curve_na():
    # Programmatic Pareto check: A dominates B on both; C trades latency for lower rmsle
    df = pd.DataFrame({
        "model": ["A_fast_good", "B_dominated", "C_slow_best", "D_dominated"],
        "warm_single_p50_ms": [2.0, 5.0, 25.0, 30.0],
        "rmsle": [0.440, 0.450, 0.431, 0.445],
    })
    pf = compute_pareto_frontier(df, "warm_single_p50_ms", "rmsle")
    assert df.loc[pf, "model"].tolist() == ["A_fast_good", "C_slow_best"]

    # Zero protected label reads across Phase 10 modules
    forbidden = ("calibration_targets", "final_test_targets", "calibration.parquet", "final_test.parquet")
    for rel in ("src/phase10_efficiency.py", "src/phase10_robustness.py", "src/phase10_interpret.py"):
        src_txt = (ROOT / rel).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in src_txt, f"Protected token {tok} found in {rel}"


def test_t17_recompute_dependent_features_perturbation_and_ood():
    sample = pd.DataFrame({
        "bldgarea": [2000.0, 3000.0],
        "lotarea": [2500.0, 4000.0],
        "lotfront": [25.0, 9170.17],
        "lotdepth": [100.0, 118.58],
        "unitsres": [2.0, 2.0],
        "numfloors": [2.0, 2.0],
        "yearbuilt": [1950.0, 2012.0],
        "latitude": [40.70, 40.72],
        "longitude": [-73.85, -73.80],
        "bldgclass": ["B1", "B1"],
        "zonedist1": ["R4", "R3X"],
        "landuse": ["01", "01"],
        "proxcode": ["1", "1"],
        "valuation_month": ["3", "3"],
        "building_area_per_unit": [1000.0, 1500.0],
        "land_area_per_unit": [1250.0, 2000.0],
        "building_area_per_floor": [1000.0, 1500.0],
    })
    recomp = recompute_dependent_features(sample.assign(bldgarea=[2400.0, np.nan]))
    assert np.isclose(recomp.loc[0, "building_area_per_unit"], 1200.0)
    assert np.isclose(recomp.loc[0, "building_area_per_floor"], 1200.0)
    assert np.isnan(recomp.loc[1, "building_area_per_unit"])
    assert np.isnan(recomp.loc[1, "building_area_per_floor"])

    # Noise perturbation repeatability & derived consistency
    p1 = apply_perturbation(sample, "numeric_noise", 0.1, ["bldgclass", "zonedist1", "landuse", "proxcode", "valuation_month"], seed=42)
    p2 = apply_perturbation(sample, "numeric_noise", 0.1, ["bldgclass", "zonedist1", "landuse", "proxcode", "valuation_month"], seed=42)
    assert np.allclose(p1["bldgarea"], p2["bldgarea"], equal_nan=True)
    assert np.allclose(p1["building_area_per_unit"], p1["bldgarea"] / p1["unitsres"], atol=1e-9, equal_nan=True)

    # OOD detector flags impossible geometry (lotfront=9170.17 / lotarea=4000) & unseen borough/negative area
    train_ok = sample.iloc[[0]].copy()
    det = OODDetector().fit(train_ok)
    query = sample.copy()
    query.loc[2] = query.loc[0]
    query.loc[2, "bldgclass"] = "Z9_UNSEEN"
    meta_q = pd.DataFrame({"borough_name": ["queens", "queens", "outer_space"]}, index=query.index)
    flags = det.evaluate(query, meta_query=meta_q)
    assert bool(flags.loc[0, "is_ood_warned"]) is False
    assert bool(flags.loc[1, "flag_impossible_geometry"]) is True
    assert bool(flags.loc[1, "flag_range_extrapolation"]) is True
    assert bool(flags.loc[2, "flag_unsupported_contract"]) is True
    assert bool(flags.loc[2, "flag_unseen_category"]) is True


def test_t18_feasible_pdp_dependency_recompute():
    sample = pd.DataFrame({
        "bldgarea": np.linspace(1000.0, 3000.0, 20),
        "lotarea": np.linspace(2000.0, 5000.0, 20),
        "unitsres": np.full(20, 2.0),
        "numfloors": np.full(20, 2.0),
        "building_area_per_unit": np.linspace(500.0, 1500.0, 20),
        "land_area_per_unit": np.linspace(1000.0, 2500.0, 20),
        "building_area_per_floor": np.linspace(500.0, 1500.0, 20),
    })

    observed_ratios = []

    def _dummy_usd_pred(df_in: pd.DataFrame) -> np.ndarray:
        observed_ratios.append(np.allclose(df_in["building_area_per_unit"], df_in["bldgarea"] / df_in["unitsres"]))
        return np.exp(12.5 + 0.0002 * df_in["bldgarea"] + 0.0002 * df_in["building_area_per_unit"])

    pdp_df, ice_df = compute_feasible_pdp_ice_ale(_dummy_usd_pred, sample, "bldgarea", n_grid=5)
    assert all(observed_ratios), "PDP/ALE failed to recompute derived ratios when varying parent bldgarea!"
    assert len(pdp_df) == 5
    assert pdp_df["grid_value"].is_monotonic_increasing
    assert pdp_df["pdp_mean_log1p"].is_monotonic_increasing
    assert not ice_df.empty


def test_phase10_persisted_deliverables_and_verification():
    req = [
        ROOT / "reports" / "efficiency.csv",
        ROOT / "reports" / "learning_curve.csv",
        ROOT / "reports" / "robustness.csv",
        ROOT / "reports" / "ood_validation.csv",
        ROOT / "reports" / "importance.csv",
        ROOT / "reports" / "phases" / "phase_10.md",
        ROOT / "reports" / "phase10" / "pareto_frontier.csv",
        ROOT / "reports" / "phase10" / "borough_pooled_vs_local.csv",
        ROOT / "reports" / "phase10" / "geographic_shift_summary.csv",
        ROOT / "reports" / "phase10" / "shap_global.csv",
        ROOT / "reports" / "phase10" / "shap_local_cases.csv",
        ROOT / "reports" / "phase10" / "shap_stacker_additivity.csv",
        ROOT / "reports" / "phase10" / "pdp_ice_ale.csv",
        ROOT / "reports" / "phase10" / "catboost_native_vs_onehot.csv",
        ROOT / "reports" / "phase10" / "socioeconomic_ethics_audit.csv",
        ROOT / "reports" / "phase10" / "verification.json",
    ]
    for p in req:
        assert p.exists(), f"Missing Phase 10 deliverable: {p}"

    lc = pd.read_csv(ROOT / "reports" / "learning_curve.csv")
    assert set(lc.loc[lc["availability_status"].str.startswith("N/A"), "train_rows"]) == {100000, 200000}

    sh_add = pd.read_csv(ROOT / "reports" / "phase10" / "shap_stacker_additivity.csv")
    assert sh_add["passed_1e_4"].all()

    ver = json.loads((ROOT / "reports" / "phase10" / "verification.json").read_text(encoding="utf-8"))
    assert ver["protected_targets_opened"] is False
    for rel_path, expected_sha in ver["artifact_hashes"].items():
        p = ROOT / artifact_path(rel_path)
        assert p.exists(), f"Missing verified Phase 10 artifact: {rel_path}"
        assert matches_digest(p, expected_sha)
