import duckdb

from src.phase02b_feature_roster import property_value
from src.phase02b_freshness import GROUP_FIELDS, profile


def test_freshness_masks_dynamic_fields_without_dropping_stable_parcel():
    fields = {field for group in GROUP_FIELDS.values() for field in group}
    columns = ", ".join(f"'10' AS {field}" for field in sorted(fields))
    with duckdb.connect() as con:
        con.execute(f"""
            CREATE TABLE hist AS SELECT 'a' AS release_id, 2022 AS sale_year,
                DATE '2022-08-01' AS sale_date, 'queens' AS borough_name,
                500 AS snapshot_age_days, 'matched_exact_bbl' AS join_status, {columns};
            CREATE TABLE vintages AS SELECT 'a' AS release,
                'building characteristics' AS feature_group,
                DATE '2019-12-31' AS source_reference_date;
        """)
        values = profile(con).filter("feature IN ('lotarea', 'bldgarea')").project(
            "policy, feature, retained, masked_for_freshness, usable"
        ).fetchall()
    assert ("365_days", "lotarea", 0, 0, 0) in values
    assert ("field_specific", "lotarea", 1, 0, 1) in values
    assert ("field_specific", "bldgarea", 1, 1, 0) in values
    assert ("unrestricted", "bldgarea", 1, 0, 1) in values


def test_property_derived_features_do_not_use_future_years_or_impossible_areas():
    from datetime import date

    day = date(2022, 1, 1)
    data = {"bldgarea": "1000", "resarea": "1500", "yearalter1": "2000", "yearalter2": "2024"}
    assert property_value("residential_floor_share", "derived", data, day) is None
    assert property_value("alteration_age", "derived", data, day) == 22
    data["resarea"] = "500"
    assert property_value("residential_floor_share", "derived", data, day) == 0.5
