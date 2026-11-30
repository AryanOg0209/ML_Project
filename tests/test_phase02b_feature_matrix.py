import csv
from datetime import date
from hashlib import sha256

import pandas as pd
import pytest

from src.phase02b_census import calculate, feature_specs, select_vintage, tract_geoid, verified_path
from src.phase02b_feature_matrix import (
    CORE_INPUTS, PLUTO, NEW_PLUTO, annotate_core_cohort, archived_property_value,
    audit_features, parcel_coordinates, write_reports,
)


def test_census_publication_boundary_and_native_geography():
    codes = {2010: "36081017600", 2020: "36081017800"}
    vintages = {2019: {codes[2010]: {"value": 1}}, 2020: {codes[2020]: {"value": 2}},
                2021: {codes[2020]: {"value": 3}}}
    assert select_vintage(date(2022, 3, 17), codes, vintages) == (2019, {"value": 1})
    assert select_vintage(date(2022, 3, 18), codes, vintages) == (2020, {"value": 2})
    assert select_vintage(date(2022, 12, 8), codes, vintages) == (2020, {"value": 2})
    assert select_vintage(date(2022, 12, 9), codes, vintages) == (2021, {"value": 3})
    assert select_vintage(date(2022, 12, 9), {**codes, 2020: None}, vintages) == (2019, {"value": 1})
    assert select_vintage(date(2019, 1, 1), codes, vintages) == (None, {})


def test_native_historical_tract_keys():
    assert tract_geoid("4", "176", 2010) == "36081017600"
    assert tract_geoid("1", "21.03", 2010) == "36061002103"
    assert tract_geoid("4", "4017600", 2020) == "36081017600"
    assert tract_geoid("4", "3017600", 2020) is None
    assert tract_geoid("4", "176.003", 2010) is None


@pytest.mark.parametrize("feature", feature_specs(), ids=lambda feature: feature.name)
def test_each_census_feature_formula_and_suppression(feature):
    estimates = {code: "2" for code in feature.numerator}
    numerator = 2 * len(feature.numerator)
    if feature.denominator:
        estimates[feature.denominator] = "20"
        denominator = 20
        if feature.denominator_exclusion:
            estimates[feature.denominator_exclusion] = "1"
            denominator -= 1
        expected = numerator / denominator
    elif feature.units.endswith("km²"):
        expected = numerator / 2
    else:
        expected = numerator
    assert calculate(feature, estimates, 2) == pytest.approx(expected)
    estimates[feature.numerator[0]] = "-666666666"
    assert calculate(feature, estimates, 2) is None


@pytest.mark.parametrize("name,meaning,formula,kind", (*PLUTO, *NEW_PLUTO), ids=[r[0] for r in (*PLUTO, *NEW_PLUTO)])
def test_each_pluto_feature_has_explicit_missing_and_value_semantics(name, meaning, formula, kind):
    day = date(2021, 7, 1)
    assert meaning and formula
    assert archived_property_value(name, kind, {}, day) is None
    values = {
        "latitude": ({"latitude": "40.7"}, 40.7), "longitude": ({"longitude": "-74"}, -74.0),
        "yearbuilt": ({"yearbuilt": "1990"}, 1990),
        "residential_floor_share": ({"bldgarea": "900", "resarea": "450"}, 0.5),
        "alteration_age": ({"yearalter1": "1990", "yearalter2": "2022"}, 31),
        "special_zoning_district": ({"spdist1": None, "zonedist1": "R4"}, "no_special_district"),
        "floodplain_2007": ({"firm07_flag": "1"}, 1),
    }
    default = "code" if kind == "category" else "1"
    source, expected = values.get(name, ({name: default}, default if kind == "category" else 1))
    assert archived_property_value(name, kind, source, day) == expected


def test_state_plane_conversion_and_unknown_coordinates():
    latitude, longitude = parcel_coordinates({"xcoord": "1036170", "ycoord": "186369"})
    assert latitude == pytest.approx(40.678, abs=0.01)
    assert longitude == pytest.approx(-73.813, abs=0.01)
    assert parcel_coordinates({"xcoord": "0", "ycoord": "0"}) == (None, None)


def test_flood_flag_requires_an_explicit_value():
    day = date(2021, 7, 1)
    assert archived_property_value("floodplain_2007", "flood", {"firm07_flag": None}, day) is None
    assert archived_property_value("floodplain_2007", "flood", {"firm07_flag": "0"}, day) == 0


def test_feature_core_cohort_reuses_frozen_freshness_mask(tmp_path):
    vintages = tmp_path / "vintages.csv"
    vintages.write_text(
        "release,feature_group,source_reference_date\n"
        "released,building characteristics,2020-01-01\nreleased,zoning,2020-01-01\n"
        "unknown,building characteristics,2020-01-01\n",
        encoding="utf-8",
    )
    raw = {**{f"raw_{name}": "1" for name in CORE_INPUTS},
           "sale_year": 2021, "borough_name": "queens", "property_type": "single_family"}
    frame = pd.DataFrame([
        dict(raw, transaction_id="boundary", release_id="released", sale_date=date(2021, 12, 31)),
        dict(raw, transaction_id="stale", release_id="released", sale_date=date(2022, 1, 1)),
        dict(raw, transaction_id="unknown", release_id="unknown", sale_date=date(2021, 12, 31)),
        dict(raw, transaction_id="incomplete", release_id="released", sale_date=date(2021, 12, 31), raw_lotarea="0"),
    ])
    result = annotate_core_cohort(frame, vintages).set_index("transaction_id")
    assert result["core_fields"].to_dict() == {"boundary": True, "stale": True, "unknown": True, "incomplete": False}
    assert result["core_after_mask"].to_dict() == {"boundary": True, "stale": False, "unknown": False, "incomplete": False}


def test_audit_detects_constant_duplicate_and_year_gap_in_development():
    dev = pd.DataFrame({"sale_year": [2019] * 1000 + [2022] * 1000,
                        "meaningful": range(2000), "copy": range(2000),
                        "constant": [1] * 2000, "late_only": [None] * 1000 + list(range(1000))})
    specs = [(name, "fixture", "", "", "", "", "numeric", "")
             for name in ("meaningful", "copy", "constant", "late_only")]
    evidence, accepted = audit_features(dev, specs)
    assert accepted == ["meaningful"]
    assert evidence["copy"][-1] == "meaningful"
    assert evidence["constant"][0].startswith("constant")
    assert evidence["late_only"][0] == "insufficient development coverage"


def test_duplicate_audit_distinguishes_scale_copy_from_outlier_correlation():
    independent = [i * 37 % 2003 for i in range(2000)]
    measure = list(range(2000))
    measure[-1] = independent[-1] = 10_000_000
    dev = pd.DataFrame({"sale_year": [2019] * 2000, "measure": measure,
                        "scale_copy": [2 * value for value in measure], "independent": independent})
    assert dev["measure"].corr(dev["independent"]) > 0.995
    specs = [(name, "fixture", "", "", "", "", "numeric", "")
             for name in ("measure", "scale_copy", "independent")]
    evidence, accepted = audit_features(dev, specs)
    assert accepted == ["measure", "independent"]
    assert evidence["scale_copy"][-1] == "measure"


def test_coverage_reports_keep_year_borough_type_and_core_cohort(tmp_path):
    development = pd.DataFrame([
        ("one", 2019, "queens", "single_family", 2017, True, True, 1),
        ("two", 2019, "queens", "single_family", 2017, True, False, None),
        ("three", 2022, "bronx", "two_family", 2019, True, True, 2),
    ], columns=("transaction_id", "sale_year", "borough_name", "property_type",
                "acs_vintage", "core_fields", "core_after_mask", "example"))
    held_out = development.iloc[[2]].drop(columns="transaction_id").assign(sale_year=2024)
    specs = [("example", "PLUTO", "", "", "", "count", "numeric", "lookup")]
    decisions, _ = audit_features(development, specs)
    result = write_reports(development, held_out, specs, decisions, decisions, ["example"], tmp_path)
    assert result["restricted_feature_matches"] == {"2024": 1}
    for filename, expected in [
        ("feature_coverage_by_group.csv", [("2019", "queens", "single_family", "2"),
                                          ("2022", "bronx", "two_family", "1"),
                                          ("2024", "bronx", "two_family", "1")]),
        ("core_cohort_feature_coverage.csv", [("2019", "queens", "single_family", "1"),
                                             ("2022", "bronx", "two_family", "1"),
                                             ("2024", "bronx", "two_family", "1")]),
    ]:
        with (tmp_path / filename).open(newline="", encoding="utf-8") as stream:
            field = "rows" if filename.startswith("feature_") else "transactions"
            assert [(row["sale_year"], row["borough_name"], row["property_type"], row[field])
                    for row in csv.DictReader(stream)] == expected


def test_census_source_check_rejects_changed_bytes(tmp_path):
    path = tmp_path / "estimates.txt"
    path.write_bytes(b"verified")
    manifest = {path.as_posix(): {"bytes": "8", "sha256": sha256(b"verified").hexdigest()}}
    assert verified_path(path, manifest) == path
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="ACS source changed"):
        verified_path(path, manifest)
