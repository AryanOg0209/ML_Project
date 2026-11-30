from datetime import date, datetime, timezone

import pytest

from src.mortgage_vintage import MortgageVintage, available_mortgage
from src.nyc_access import sales_paths


@pytest.mark.parametrize("role", ["final", "final_features", "final_targets", "calibration", "../final"])
def test_sensitive_roles_refused_before_path_lookup(tmp_path, role):
    with pytest.raises(PermissionError):
        sales_paths(tmp_path / "does-not-exist", role)


@pytest.mark.parametrize(("stored_year", "sale_date"), [
    (2024, "2024-05-10"),
    (2019, "2024-05-10"),
    (2023, "2023-05-10"),
    (2022, "2022-05-10"),
])
def test_mislabeled_partition_is_rejected_before_classification(tmp_path, monkeypatch, stored_year, sale_date):
    import duckdb
    from src import phase02b

    with duckdb.connect() as con:
        for year in (2019, 2020, 2021, 2022):
            for borough in range(5):
                path = tmp_path / f"year={year}" / f"borough={borough}" / "data.parquet"
                path.parent.mkdir(parents=True)
                poisoned = year == 2019 and borough == 0
                actual_year = stored_year if poisoned else year
                actual_date = sale_date if poisoned else f"{year}-05-10"
                con.sql(f"""SELECT {actual_year} AS sale_year, DATE '{actual_date}' AS sale_date,
                                   123456789 AS sale_price""").write_parquet(str(path))

        def unexpected_classification(*args):
            pytest.fail("Development attempted to classify labels from misfiled rows")

        monkeypatch.setattr(phase02b, "classify_sales", unexpected_classification)
        with pytest.raises(PermissionError, match="permitted years"):
            phase02b.development_sales(con, tmp_path)


def test_mortgage_revision_and_publication_boundary():
    def stamp(day, hour=17):
        return datetime(2022, 11, day, hour, tzinfo=timezone.utc)

    first = MortgageVintage(date(2022, 11, 10), stamp(10), 7.08)
    new = MortgageVintage(date(2022, 11, 17), stamp(17), 6.61)
    revised = MortgageVintage(date(2022, 11, 17), stamp(18), 6.62)
    rows = [revised, first, new]
    assert available_mortgage(rows, stamp(9)) is None
    assert available_mortgage([], stamp(17)) is None
    assert available_mortgage(rows, stamp(17, 16)) == first
    assert available_mortgage(rows, stamp(17)) == new
    assert available_mortgage(rows, stamp(18)) == revised
    with pytest.raises(ValueError, match="Ambiguous"):
        available_mortgage([new, new], stamp(18))


def test_restricted_inventory_exports_counts_and_integrity_only(tmp_path, monkeypatch):
    import csv
    import duckdb
    from src import nyc_access

    sales = tmp_path / "sales"
    reports = tmp_path / "reports"
    monkeypatch.setattr(nyc_access, "ROLES", {"calibration": (2023,), "final": (2024,)})
    with duckdb.connect() as con:
        for year in (2023, 2024):
            for n in range(5):
                path = sales / f"year={year}" / f"borough={n}" / "data.parquet"
                path.parent.mkdir(parents=True)
                con.sql(f"""
                    SELECT {year} AS sale_year, 'borough' AS borough_name,
                           '100001000{n+1}' AS bbl, '2024-05-10' AS sale_date,
                           '01 ONE FAMILY' AS building_class_category,
                           false AS is_condo, false AS is_coop, 912345 AS sale_price
                """).write_parquet(str(path))
    nyc_access.aggregate_inventory(sales, reports)
    with (reports / "restricted_waterfall.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[-1]["surviving"] == "5"
    assert all(int(row["previous"]) - int(row["excluded"]) == int(row["surviving"]) for row in rows)
    assert all("912345" not in path.read_text() for path in reports.glob("*.csv"))
    with (reports / "partition_integrity.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 10
    restricted = tmp_path / "restricted"
    nyc_access.materialize_restricted(sales, restricted, reports)
    with duckdb.connect() as con:
        features = con.read_parquet(str(restricted / "final/features/cohort.parquet"))
        targets = con.read_parquet(str(restricted / "final/targets/cohort.parquet"))
        assert "sale_price" not in features.columns
        assert targets.columns == ["transaction_id", "sale_price"]
        assert features.project("transaction_id").fetchall() == targets.project("transaction_id").fetchall()


def test_historical_inventory_needs_only_restricted_features(tmp_path):
    import csv
    import duckdb
    from src.nyc_access import historical_inventory
    from src.pluto_archive import FIELDS

    with duckdb.connect() as con:
        for role, year in (("calibration", 2023), ("final", 2024)):
            destination = tmp_path / role / "features" / "cohort.parquet"
            destination.parent.mkdir(parents=True)
            con.sql(f"""
                SELECT 'id{year}' AS transaction_id, '1000010001' AS bbl,
                       DATE '{year}-01-01' AS sale_date, {year} AS sale_year,
                       'manhattan' AS borough_name, 'single_family' AS property_type
            """).write_parquet(str(destination))
        attributes = ", ".join(f"'{('R1' if field == 'zonedist1' else '1')}' AS {field}" for field in FIELDS)
        con.execute(f"""
            CREATE TABLE releases AS SELECT '22v1' AS release_id,
                TIMESTAMPTZ '2022-07-12T11:49:19Z' AS available_at,
                DATE '2022-05-31' AS reference_date, 'fixture' AS evidence_url;
            CREATE TABLE parcels AS SELECT '22v1' AS release_id,
                '1000010001' AS bbl, {attributes};
            CREATE TEMP TABLE matched AS SELECT 'matched_exact_bbl' AS join_status,
                '22v1' AS release_id,
                TIMESTAMPTZ '2022-07-12T11:49:19Z' AS available_at,
                TIMESTAMPTZ '2022-10-01T04:00:00Z' AS prediction_timestamp,
                DATE '2022-10-01' AS sale_date, 2022 AS sale_year, 'manhattan' AS borough_name,
                'single_family' AS property_type,
                123 AS snapshot_age_days, {attributes};
        """)
        historical_inventory(con, tmp_path, tmp_path, include_development=True)
        with (tmp_path / "restricted_historical_counts.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["core_fields_present"] for row in rows] == ["1", "1"]
        with (tmp_path / "historical_freshness_retention.csv").open(newline="") as stream:
            retention = list(csv.DictReader(stream))
        assert [(row["sale_year"], row["retained"]) for row in retention if row["max_days"] == "365"] == [
            ("2022", "1"), ("2023", "1"), ("2024", "0")
        ]
        assert all("transaction_id" not in path.read_text() for path in tmp_path.glob("*.csv"))
        with (tmp_path / "historical_core_exclusions.csv").open(newline="") as stream:
            assert [(row["outcome"],row["transactions"]) for row in csv.DictReader(stream)] == [
                ("complete_after_mask", "1"), ("complete_after_mask", "1"), ("complete_after_mask", "1")
            ]
        features = tmp_path / "calibration/features/cohort.parquet"
        replacement = features.with_name("poisoned.parquet")
        con.read_parquet(str(features)).project("*, 123456789 AS sale_price").write_parquet(str(replacement))
        replacement.replace(features)
        with pytest.raises(ValueError, match="Unexpected columns"):
            historical_inventory(con, tmp_path, tmp_path)
