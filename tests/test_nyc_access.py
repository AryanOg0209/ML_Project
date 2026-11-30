from datetime import date, datetime, timezone

import pytest

from src.mortgage_vintage import MortgageVintage, available_mortgage
from src.nyc_access import sales_paths


@pytest.mark.parametrize("role", ["final", "final_features", "final_targets", "calibration", "../final"])
def test_sensitive_roles_refused_before_path_lookup(tmp_path, role):
    with pytest.raises(PermissionError):
        sales_paths(tmp_path / "does-not-exist", role)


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
