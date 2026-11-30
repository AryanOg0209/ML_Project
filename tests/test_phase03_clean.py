import json
from pathlib import Path

import pandas as pd
import pytest

from src.phase03_clean import check_gates, clean, policy_digest, select_features

POLICY = json.loads(Path("configs/phase03_cleaning.json").read_text(encoding="utf-8-sig"))


def fixture():
    return pd.DataFrame({"transaction_id":["a","b","c"],"sale_year":[2019]*3,
                         "sale_date":["2019-01-01"]*3,"property_type":["single_family"]*3,
                         "lotarea":[1000,0,2_000_000],"bldgarea":[1500,2000,3000],
                         "yearbuilt":[1920,2000,1910],"unitsres":[1,1,1],
                         "bldgclass":["A1"]*3,"zonedist1":["R1-2"]*3,"core_after_mask":[True]*3,
                         "latitude":[40.7,100,40.7],"longitude":[-74.0,-74.0,-74.0],
                         "alteration_age":[101,0,0], "numfloors":[2,0,2],"numbldgs":[1]*3,
                         "lotfront":[40]*3,"lotdepth":[100]*3,"bldgfront":[30]*3,"bldgdepth":[40]*3})


def test_cleaning_masks_invalid_keeps_extremes_and_sources():
    raw = fixture()
    cleaned, audit = clean(raw, POLICY)
    assert cleaned.transaction_id.tolist() == ["a","b","c"]
    assert cleaned.property_age.tolist() == [99,19,109]
    assert cleaned.building_area_per_floor.iloc[0] == 750
    assert pd.isna(cleaned.building_area_per_floor.iloc[1])
    assert pd.isna(cleaned.alteration_age.iloc[0])
    assert pd.isna(cleaned.latitude.iloc[1])
    assert audit.primary_reason.fillna("keep").tolist() == ["keep","invalid_lotarea","keep"]
    assert cleaned.lotarea.iloc[2] == 2_000_000
    assert raw.latitude.iloc[1] == 100


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("yearbuilt", 2020, "invalid_yearbuilt"),
    ("zonedist1", "?", "invalid_zoning"),
    ("unitsres", 4, "invalid_unitsres"),
    ("bldgclass", "?", "invalid_bldgclass"),
    ("property_type", "cooperative", "outside_scope"),
    ("core_after_mask", False, "missing_or_stale_core"),
])
def test_exclusion_reasons(field, value, reason):
    raw = fixture()
    raw.loc[0,field] = value
    _, audit = clean(raw, POLICY)
    assert audit.primary_reason.iloc[0] == reason


def test_repeated_properties_need_distinct_transactions():
    raw = fixture().assign(bbl="1000010001")
    assert clean(raw, POLICY)[0].shape[0] == 3
    raw.loc[1,"transaction_id"] = "a"
    with pytest.raises(ValueError, match="duplicated"):
        clean(raw, POLICY)


@pytest.mark.parametrize("field", ["sale_price","price_per_sqft","transaction_id","bbl","sale_year"])
def test_forbidden_feature_denied(field):
    with pytest.raises(ValueError, match="Forbidden"):
        select_features(fixture(), [field], POLICY)


def test_selection_drops_duplicates_and_rejects_held_out():
    dev = fixture().assign(first=[1,2,3], second=[1,2,3])
    fields, audit = select_features(dev, ["first","second"], POLICY)
    assert fields == ["first"]
    assert audit["second"] == "exact duplicate"
    with pytest.raises(ValueError, match="development"):
        select_features(dev.assign(sale_year=2024), ["first"], POLICY)


def test_formal_minimum_gates_and_hash():
    assert check_gates(100000,50,POLICY) == {"records_pass":True,"features_pass":True}
    assert check_gates(99999,49,POLICY) == {"records_pass":False,"features_pass":False}
    assert policy_digest(POLICY) == policy_digest(dict(reversed(list(POLICY.items()))))
    assert policy_digest(POLICY) != policy_digest({**POLICY,"minimum_price_usd":5000})


def test_frozen_policy_rejects_tampering(tmp_path):
    from src.phase03_clean import assert_frozen

    policy = {"a": 1}
    signature = policy_digest(policy)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({**policy, "sha256":signature}))
    assert assert_frozen(path, signature) == policy
    path.write_text(json.dumps({"a":2, "sha256":signature}))
    with pytest.raises(ValueError, match="changed"):
        assert_frozen(path, signature)


def test_verifier_rejects_protected_target_path_before_opening(tmp_path):
    from src.phase03_verify import verify

    rules = {"rules": POLICY, "selected_features": ["lotarea"]}
    signature = policy_digest(rules)
    (tmp_path / "frozen_policy.json").write_text(json.dumps({**rules, "sha256":signature}))
    (tmp_path / "summary.json").write_text(json.dumps({"policy_sha256":signature}))
    (tmp_path / "canonical_schema.csv").write_text("role,feature\nmodel_feature,lotarea\n")
    (tmp_path / "sequential_waterfall.csv").write_text("previous,excluded,surviving\n1,0,1\n")
    (tmp_path / "partition_manifest.csv").write_text(
        "role,year,kind,path\nfinal,2024,features,final/2024_targets.parquet\n"
    )
    with pytest.raises(PermissionError, match="feature partition"):
        verify(tmp_path)
