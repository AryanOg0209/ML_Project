from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.phase11_calibrate import calibrate, calibration_data
from src.phase11_comparables import ComparableIndex
from src.phase11_inference import Request, ServingBundle, predict_price, verify_lock, what_if
from src.phase11_intervals import bounds, conformal_quantile, discrepancy, fit_intervals
from src.phase11_training import LOCK, RULES, design, read, strict_manifest


def test_t19_conformal_rank_and_log1p_bounds():
    assert conformal_quantile([4, 1, 0, 2], 0.8) == 4
    assert conformal_quantile([0, 1], 0.8) is None
    assert conformal_quantile([4, 1, 0, 2, 3], 0.5) == 2
    row = pd.DataFrame({"point": [1., 100.], "spread": [0., .2], "borough_name": ["bronx", "queens"]})
    low, high = bounds(row, {"global": 1.}, "global", {})
    np.testing.assert_allclose(high, (row.point + 1) * np.e - 1)
    assert low[0] == 0 and (low <= row.point).all() and (row.point <= high).all()


def test_t19_group_calibration_fallback_and_observed_discrepancy():
    rules = read(RULES) | {"minimum_segment_rows": 8}
    rows = pd.DataFrame({"actual": [60, 150] * 6, "point": [100] * 12,
                         "spread": [.02] * 12, "borough_name": ["bronx"] * 10 + ["queens"] * 2})
    params = fit_intervals(rows, rules)
    assert set(params["borough"]) == {"bronx"}
    low, high = bounds(rows, params, "borough", rules)
    reference = bounds(rows, params, "global", rules)
    assert low[-1] == reference[0][-1] and high[-1] == reference[1][-1]
    assert discrepancy(100, 160, 80, 140, False, .1)["status"] == "potentially_above_estimate"
    assert discrepancy(100, 60, 80, 140, False, .1)["status"] == "potentially_below_estimate"
    assert discrepancy(100, 160, 80, 140, True, .1)["status"] == "review_required"
    assert discrepancy(100, 105, 97, 104, False, .1, "listing")["price_kind"] == "listing"


def test_t19_preflight_refuses_sealed_role_and_disjoint_access(monkeypatch):
    with pytest.raises(PermissionError):
        strict_manifest(("final",))
    same = pd.DataFrame({"sale_date": [pd.Timestamp("2022-01-01")], "property_hash": ["same"]})
    monkeypatch.setattr("src.phase11_calibrate.strict_manifest", lambda _: same)
    with pytest.raises(PermissionError):
        calibration_data({})


def test_t19_rejects_property_overlap_even_with_expected_calibration_count(monkeypatch):
    training = pd.DataFrame({"sale_date": [pd.Timestamp("2022-01-01")], "property_hash": ["shared"]},
                            index=["older-id"])
    calibration = pd.DataFrame({"sale_date": [pd.Timestamp("2023-01-01")] * 17377,
                                "property_hash": ["shared"] + ["other"] * 17376})
    monkeypatch.setattr("src.phase11_calibrate.strict_manifest",
                        lambda roles: calibration if roles == ("calibration",) else training)
    with pytest.raises(PermissionError, match="disjoint frozen"):
        calibration_data({})


def test_t19_calibration_verifies_lock_before_access(monkeypatch, tmp_path):
    def bad_bundle(**_):
        raise ValueError("Lock check failed")

    def target_read(*_):
        pytest.fail("Target access attempted before the lock was verified")

    monkeypatch.setattr("src.phase11_calibrate.REPORTS", tmp_path)
    monkeypatch.setattr("src.phase11_calibrate.ServingBundle", bad_bundle)
    monkeypatch.setattr("src.phase11_calibrate.calibration_data", target_read)
    with pytest.raises(ValueError, match="Lock check failed"):
        calibrate()


def test_t19_tampered_lock_is_rejected(tmp_path):
    lock = tmp_path / "lock.json"
    lock.write_text('{"lock_sha256":"bad"}', encoding="utf8")
    with pytest.raises(ValueError, match="model lock"):
        verify_lock(lock)


def test_t20_comparable_filter_excludes_stale_same_and_unpublished():
    date_cutoff = pd.Timestamp("2023-01-01")
    sales = pd.DataFrame({
        "latitude": [40.72] * 6, "longitude": [-73.83] * 6, "bldgarea": [1500.] * 6,
        "yearbuilt": [1940] * 6, "borough_name": ["queens"] * 6, "property_type": ["single_family"] * 6,
        "price": [500000, 900000, 800000, 700000, 600000, 510000],
        "property_hash": ["other", "same", "other", "other", "other", "other"],
        "sale_date": pd.to_datetime(["2022-04-01"] * 3 + ["2018-01-01", "2023-01-03", "2021-07-02"]),
        "available_at": pd.to_datetime(["2022-05-01", "2022-05-01", "2023-01-01", "2018-02-01",
                                        "2023-01-04", "2021-08-02"]),
    }, index=["a", "b", "c", "d", "e", "f"])
    index = ComparableIndex(sales, read(RULES) | {"minimum_comparables": 1}, "manhattan")
    prop = sales.iloc[0]
    result = index.find(prop, date_cutoff, "queens", "single_family", "same", "f")
    assert [row["sale_price_usd"] for row in result] == [500000]
    assert index.find(prop, date_cutoff, "queens", "single_family") == []


def test_t20_when_inputs_change_descendants_and_geometry_are_recomputed():
    cfg = read(RULES)
    x = pd.DataFrame({"lotarea": [2400.], "bldgarea": [1200.], "lotfront": [9000.], "lotdepth": [100.],
                      "unitsres": [2.], "valuation_month": ["12"], "building_area_per_unit": [999.]})
    module = ServingBundle.__new__(ServingBundle)
    module.lock = {"raw_feature_schema": list(x), "categories": ["valuation_month"]}
    module.rules = cfg
    meta = pd.DataFrame({"sale_date": pd.to_datetime(["2023-06-01"])})
    prepared = module.prepare(x, meta, "full")
    assert prepared.valuation_month.iloc[0] == "6"
    assert prepared.building_area_per_unit.iloc[0] == 600
    assert np.isnan(design(prepared, "geometry", cfg).lotfront.iloc[0])
    limited = module.prepare(x, meta, "limited")
    assert limited.building_area_per_unit.iloc[0] == 600 and np.isnan(limited.lotfront.iloc[0])


@pytest.mark.skipif(not LOCK.exists(), reason="requires a fitted Phase 11 bundle")
def test_t19_t20_verified_serialization_modes_and_post_prediction_price():
    bundle = ServingBundle()
    request = Request(date(2023, 6, 1), "queens", "single_family",
                      {"lotarea": 2400, "bldgarea": 1450, "unitsres": 1, "yearbuilt": 1950,
                       "numfloors": 2, "latitude": 40.72, "longitude": -73.83})
    expected = predict_price(bundle, request)
    changed = predict_price(bundle, replace(request, observed_price_usd=4 * expected.estimate_usd))
    assert expected.discrepancy is None
    assert changed.estimate_usd == expected.estimate_usd and changed.interval_usd == expected.interval_usd
    assert changed.discrepancy["gap_percent_of_estimate"] == pytest.approx(300.)
    assert expected.interval_usd[0] <= expected.estimate_usd <= expected.interval_usd[1]
    full = predict_price(bundle, replace(request, mode="full", source_available_on=date(2023, 5, 31)))
    raw = pd.DataFrame([request.fields])
    meta = pd.DataFrame({"sale_date": [pd.Timestamp(request.valuation_date)],
                         "borough_name": [request.borough], "property_type": [request.property_type]})
    for mode, value in (("full", full), ("limited", expected)):
        scored, _, _ = bundle.score(raw, meta, mode)
        assert scored.point.iloc[0] == value.estimate_usd
    variations = what_if(bundle, request, "bldgarea", [1200, 1550])
    assert len(variations) == 2 and all(row.discrepancy is None for row in variations)
    with pytest.raises(ValueError, match="Unexpected predictor field"):
        predict_price(bundle, replace(request, fields={**request.fields, "sale_price": 600000}))
    with pytest.raises(ValueError, match="retrospective window"):
        predict_price(bundle, replace(request, valuation_date=date(2025, 1, 1)))
