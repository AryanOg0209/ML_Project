"""Phase 09 automated tests for T15: dependency ablation, train-only MI, viz parity & error privacy."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from src.portability import artifact_path, matches_digest
import pandas as pd
import pytest

from src.phase09_ablation import (
    ROOT,
    build_ablation_conditions,
    build_feature_groups,
    compute_training_mi_ranking,
    load_config,
    resolve_removed_columns,
)


def _canonical_59_columns() -> list[str]:
    # Tracked copy, pinned by the predictor lock, so this check needs no external data.
    path = ROOT / "reports/phase03/canonical_schema.csv"
    lock = json.loads((ROOT / "reports/selection_lock.json").read_text(encoding="utf-8-sig"))
    assert matches_digest(path, lock["canonical_schema_sha256"])
    schema = pd.read_csv(path)
    return schema.loc[schema["role"] == "model_feature", "feature"].tolist()


def test_transitive_dependency_removal_and_disjoint_groups():
    cfg = load_config()
    cols = _canonical_59_columns()
    assert len(cols) == 59

    groups = build_feature_groups(cols, cfg)
    flat = [c for mems in groups.values() for c in mems]
    assert len(flat) == 59 and set(flat) == set(cols)

    # Removing raw bldgarea must transitively remove both bldgarea-derived features
    kept_b, direct_b, trans_b = resolve_removed_columns(["bldgarea"], cols, cfg)
    assert direct_b == ["bldgarea"]
    assert set(trans_b) == {"building_area_per_unit", "building_area_per_floor"}
    assert "land_area_per_unit" in kept_b

    # Removing structure_and_age removes numfloors -> transitively removes building_area_per_floor only
    kept_s, _, trans_s = resolve_removed_columns(groups["structure_and_age"], cols, cfg)
    assert trans_s == ["building_area_per_floor"]
    assert "building_area_per_unit" in kept_s

    # Removing size_and_units removes bldgarea, lotarea, unitsres -> removes all 3 engineered ratios
    conditions = {c["condition"]: c for c in build_ablation_conditions(cols, cfg)}
    sz = conditions["minus_size_and_units"]
    assert set(sz["transitive_removed"]) == {
        "building_area_per_unit",
        "land_area_per_unit",
        "building_area_per_floor",
    }
    for desc in ("building_area_per_unit", "land_area_per_unit", "building_area_per_floor"):
        assert desc not in sz["kept_columns"]


def test_mi_selection_train_only_poison_invariance():
    rng = np.random.default_rng(42)
    n = 500
    cols = _canonical_59_columns()
    data = {}
    cats = ["bldgclass", "proxcode", "irrlotcode", "lottype", "bsmtcode", "zonedist1", "landuse", "splitzone", "special_zoning_district", "valuation_month"]
    for c in cols:
        if c in cats:
            data[c] = rng.choice(["A", "B", "C"], size=n)
        else:
            data[c] = rng.normal(100.0, 20.0, size=n)
    df = pd.DataFrame(data)
    # Force strong signal in bldgarea and lotarea
    y = pd.Series(np.exp(12.0 + 0.04 * df["bldgarea"] + 0.035 * df["lotarea"] + rng.normal(0.0, 0.02, size=n)))

    tr_idx = np.arange(350)
    va_idx = np.arange(350, 500)

    # Normal validation vs extreme poisoned validation outside tr_idx
    rk_a = compute_training_mi_ranking(df.iloc[tr_idx], y.iloc[tr_idx], cats, cols, seed=42, sample_cap=350)
    df_poison = df.copy()
    df_poison.iloc[va_idx, df_poison.columns.get_loc("bldgarea")] = 1e9
    y_poison = y.copy()
    y_poison.iloc[va_idx] = 1e12
    rk_b = compute_training_mi_ranking(df_poison.iloc[tr_idx], y_poison.iloc[tr_idx], cats, cols, seed=42, sample_cap=350)

    assert np.allclose(rk_a["mi_log1p"].to_numpy(), rk_b["mi_log1p"].to_numpy(), atol=1e-12)
    assert list(rk_a["feature"]) == list(rk_b["feature"])
    assert set(rk_a.head(3)["feature"]).issuperset({"bldgarea", "lotarea"})


def test_phase09_zero_protected_label_references():
    forbidden = ("calibration_targets", "final_test_targets", "calibration.parquet", "final_test.parquet")
    for rel in ("src/phase09_ablation.py", "src/phase09_viz_errors.py"):
        src_text = (ROOT / rel).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in src_text, f"Protected token {tok} found in {rel}"


def test_phase09_persisted_outputs_parity_and_privacy():
    req_files = [
        ROOT / "reports" / "ablation_groups.csv",
        ROOT / "reports" / "feature_selection.csv",
        ROOT / "reports" / "segment_errors.csv",
        ROOT / "reports" / "hardest_houses.csv",
        ROOT / "reports" / "viz_summary.md",
        ROOT / "reports" / "phase09" / "ablation_summary.json",
        ROOT / "reports" / "phase09" / "viz_summary.json",
        ROOT / "reports" / "phase09" / "errors_summary.json",
        ROOT / "reports" / "phase09" / "viz_manifest.csv",
        ROOT / "reports" / "phase09" / "temporal_monthly_stats.csv",
        ROOT / "reports" / "phase09" / "heteroscedasticity_stats.csv",
        ROOT / "reports" / "phase09" / "outlier_lotfront_audit.csv",
        ROOT / "reports" / "phase09" / "temporal_shift_2019_2022.csv",
        ROOT / "reports" / "phase09" / "covariate_drift_psi.csv",
        ROOT / "reports" / "phase09" / "ensemble_stability.csv",
        ROOT / "reports" / "phase09" / "ensemble_constituent_corr.csv",
        ROOT / "reports" / "phase09" / "ensemble_constituent_vif.csv",
        ROOT / "reports" / "phase09" / "ensemble_vs_gbm_comparison.csv",
    ]
    for p in req_files:
        assert p.exists(), f"Missing Phase 09 deliverable: {p}"

    for sfile in ("ablation_summary.json", "viz_summary.json", "errors_summary.json"):
        meta_j = json.loads((ROOT / "reports" / "phase09" / sfile).read_text(encoding="utf-8"))
        assert meta_j["protected_targets_opened"] is False

    # Ablation verification
    ab = pd.read_csv(ROOT / "reports" / "ablation_groups.csv")
    sz_rows = ab[ab["condition"] == "minus_size_and_units"]
    assert not sz_rows.empty
    assert (sz_rows["kept_feature_count"] == 47).all()
    assert "building_area_per_unit" in str(sz_rows.iloc[0]["transitive_removed"])

    # Feature selection curve & re-tune verification
    fs = pd.read_csv(ROOT / "reports" / "feature_selection.csv")
    assert set([3, 10, 20, 35, 50, 59]).issubset(set(fs["k"].unique()))
    assert fs["tuned_for_subset"].any()

    # Visualization manifest -> PNG + backing CSV check
    vm = pd.read_csv(ROOT / "reports" / "phase09" / "viz_manifest.csv")
    assert len(vm) >= 6
    for _, row in vm.iterrows():
        fig_p = ROOT / artifact_path(row["figure"])
        assert fig_p.exists() and fig_p.stat().st_size > 10_000, f"Missing/tiny plot {fig_p}"
        for bpath in str(row["backing_csv"]).split(";"):
            assert (ROOT / artifact_path(bpath)).exists(), f"Missing backing CSV {bpath}"

    # Privacy checks on hardest_houses.csv
    hh = pd.read_csv(ROOT / "reports" / "hardest_houses.csv")
    assert len(hh) >= 50
    bad_col_tokens = ("address", "street", "bbl", "block", "lot_num", "zip")
    for col in hh.columns:
        low = col.lower()
        for bad in bad_col_tokens:
            assert bad not in low, f"Privacy-sensitive column detected: {col}"
    assert hh["property_hash"].astype(str).apply(lambda s: bool(re.fullmatch(r"[0-9a-f]{64}", s))).all()
    drivers_joined = " ".join(hh["possible_driver"].astype(str)).lower()
    assert "confirmed distressed" not in drivers_joined
    assert "confirmed family" not in drivers_joined

    # Outlier 9170.17 audit + ensemble comparison check
    oa = pd.read_csv(ROOT / "reports" / "phase09" / "outlier_lotfront_audit.csv")
    assert "ridge_boxcox_uncapped_raw" in set(oa["variant"])
    assert "huber_log_stack_top5_raw" in set(oa["variant"])
    comp = pd.read_csv(ROOT / "reports" / "phase09" / "ensemble_vs_gbm_comparison.csv")
    assert set(comp["candidate"]) == {"single_gbm", "huber_log_stack_top5_provisional"}

    # SHA-256 verification manifest parity
    import hashlib
    ver = json.loads((ROOT / "reports" / "phase09" / "verification.json").read_text(encoding="utf-8"))
    assert ver["protected_targets_opened"] is False
    for rel_path, expected_sha in ver["artifact_hashes"].items():
        p = ROOT / artifact_path(rel_path)
        assert p.exists(), f"Missing verified Phase 09 artifact: {rel_path}"
        assert matches_digest(p, expected_sha), f"SHA mismatch: {rel_path}"
