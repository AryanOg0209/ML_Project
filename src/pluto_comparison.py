"""Report historical coverage and field changes on development transactions."""
import argparse
import csv
from pathlib import Path

import duckdb

from src.phase02b import CORE_FIELDS_PRESENT, NYC, PHASE
from src.pluto_archive import FIELDS


def profile_historical_fields(con):
    """Measure usable values per field and development year without prices."""
    categories = {"zonedist1", "landuse", "bldgclass"}
    positive = {"lotarea", "bldgarea", "yearbuilt", "yearalter1", "yearalter2",
                "unitsres", "unitstotal", "numfloors"}
    years = {"yearbuilt", "yearalter1", "yearalter2"}
    queries = []
    for field in FIELDS:
        value = f"nullif(trim({field}), '')" if field in categories else f"try_cast({field} AS DOUBLE)"
        numeric = "value" if field not in categories else "NULL::DOUBLE"
        if field not in categories:
            valid = f"isfinite({value}) AND {value} {'>' if field in positive else '>='} 0"
            if field in years:
                valid += f" AND {value} <= sale_year"
            value = f"CASE WHEN {valid} THEN {value} END"
        queries.append(f"""
            SELECT sale_year, '{field}' AS field, count(*) AS matched,
                   count(*) - count(value) AS missing_or_invalid,
                   count(DISTINCT value) AS distinct_values,
                   quantile_cont({numeric}, 0.10) AS p10, quantile_cont({numeric}, 0.90) AS p90,
                   max(value_count) FILTER (WHERE value IS NOT NULL) AS modal_frequency
            FROM (
                SELECT *, count(*) OVER (PARTITION BY sale_year, value) AS value_count
                FROM (
                    SELECT sale_year, {value} AS value FROM hist WHERE join_status = 'matched_exact_bbl'
                )
            )
            GROUP BY sale_year
        """)
    return con.sql(" UNION ALL ".join(queries) + " ORDER BY sale_year, field")


def compare(historical_only=False, *, run_dir=None):
    reports = PHASE if run_dir is None else run_dir
    history = NYC / "phase02b" if run_dir is None else run_dir
    with duckdb.connect(config={"memory_limit": "256MB", "threads": 2}) as con:
        historical = con.read_parquet(str(history / "historical_development.parquet"))
        if "sale_price" in historical.columns:
            raise ValueError("Historical development audit must exclude sale prices")
        historical.create_view("hist")
        violations, candidates, distinct_ids, forbidden_years = con.sql("""
            SELECT count(*) FILTER (WHERE available_at > prediction_timestamp),
                   count(*), count(DISTINCT transaction_id),
                   count(*) FILTER (WHERE sale_year IS NULL OR sale_year NOT BETWEEN 2019 AND 2022) FROM hist
        """).fetchall()[0]
        if violations or forbidden_years or candidates != distinct_ids:
            raise ValueError("Historical audit failed chronology or identity checks")
        profile_historical_fields(con).write_csv(str(reports / "historical_field_profile.csv"))
        con.sql("""
            SELECT sale_year, borough_name, property_type, release_id, join_status,
                   count(*) AS records, min(snapshot_age_days) AS min_age_days,
                   median(snapshot_age_days) AS median_age_days, max(snapshot_age_days) AS max_age_days
            FROM hist GROUP BY ALL ORDER BY ALL
        """).write_csv(str(reports / "historical_development_coverage.csv"))
        con.sql("""
            WITH ages AS (
                SELECT *, date_diff('day', CAST(timezone('America/New_York', available_at) AS DATE),
                                    sale_date) AS publication_age
                FROM hist WHERE join_status='matched_exact_bbl'
            ), stacked AS (
                SELECT sale_year, quarter(sale_date) AS quarter, borough_name,
                       property_type, release_id, 'reference_proxy' AS age_basis,
                       snapshot_age_days AS age_days FROM ages
                UNION ALL
                SELECT sale_year, quarter(sale_date), borough_name,
                       property_type, release_id, 'availability_evidence', publication_age FROM ages
            )
            SELECT sale_year, quarter, borough_name, property_type, release_id, age_basis,
                   count(*) AS records, min(age_days) AS min_days, avg(age_days) AS mean_days,
                   median(age_days) AS median_days, quantile_cont(age_days, 0.90) AS p90_days,
                   quantile_cont(age_days, 0.95) AS p95_days, max(age_days) AS max_days
            FROM stacked GROUP BY ALL ORDER BY ALL
        """).write_csv(str(reports / "snapshot_freshness.csv"))
        con.sql(f"""
            WITH scored AS (
                SELECT *, join_status='matched_exact_bbl' AND
                    (max_days IS NULL OR snapshot_age_days<=max_days) AS retained
                FROM hist CROSS JOIN (VALUES (90),(180),(365),(730),(NULL)) thresholds(max_days)
            )
            SELECT max_days, sale_year, borough_name, property_type, count(*) AS candidates,
               count(*) FILTER (WHERE join_status='matched_exact_bbl') AS matched,
               count(*) FILTER (WHERE retained) AS retained,
               count(*) FILTER (WHERE join_status='matched_exact_bbl' AND NOT retained) AS stale,
               count(*) FILTER (WHERE retained AND {CORE_FIELDS_PRESENT}) AS core_fields_present
            FROM scored GROUP BY ALL ORDER BY ALL
        """).write_csv(str(reports / "freshness_thresholds.csv"))
        con.sql("""
            SELECT borough_name,
                   round(100*avg((join_status='matched_exact_bbl')::INTEGER)
                       FILTER (WHERE sale_year=2019),2) AS "2019",
                   round(100*avg((join_status='matched_exact_bbl')::INTEGER)
                       FILTER (WHERE sale_year=2020),2) AS "2020",
                   round(100*avg((join_status='matched_exact_bbl')::INTEGER)
                       FILTER (WHERE sale_year=2021),2) AS "2021",
                   round(100*avg((join_status='matched_exact_bbl')::INTEGER)
                       FILTER (WHERE sale_year=2022),2) AS "2022"
            FROM hist GROUP BY borough_name ORDER BY borough_name
        """).write_csv(str(reports / "coverage_heatmap_values.csv"))
        con.sql("""
            SELECT sale_year, count(*) AS candidates,
                   count(*) FILTER (WHERE join_status='matched_exact_bbl') AS matched,
                   count(*) FILTER (WHERE available_at>prediction_timestamp) AS future_matches,
                   median(snapshot_age_days) AS median_age_days,
                   max(snapshot_age_days) AS max_age_days
            FROM hist GROUP BY sale_year ORDER BY sale_year
        """).write_csv(str(reports / "historical_development_summary.csv"))
        if (PHASE / "documented_source_vintages.csv").exists():
            with (PHASE / "documented_source_vintages.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = [(row["release"], row["feature_group"], row["dataset"], row["source_reference_date"])
                        for row in csv.DictReader(stream)]
            con.execute("CREATE TEMP TABLE vintages(release_id VARCHAR, feature_group VARCHAR, dataset VARCHAR, source_reference_date DATE)")
            con.executemany("INSERT INTO vintages VALUES (?, ?, ?, ?::DATE)", rows)
            con.sql("""
                SELECT h.sale_year, h.release_id, v.feature_group, v.dataset,
                       count(*) AS records,
                       min(date_diff('day', v.source_reference_date::DATE, h.sale_date)) AS min_days,
                       avg(date_diff('day', v.source_reference_date::DATE, h.sale_date)) AS mean_days,
                       median(date_diff('day', v.source_reference_date::DATE, h.sale_date)) AS median_days,
                       quantile_cont(date_diff('day',v.source_reference_date::DATE,h.sale_date),0.90) AS p90_days,
                       quantile_cont(date_diff('day',v.source_reference_date::DATE,h.sale_date),0.95) AS p95_days,
                       max(date_diff('day', v.source_reference_date::DATE, h.sale_date)) AS max_days
                FROM hist h JOIN vintages v ON h.release_id=v.release_id
                WHERE h.join_status='matched_exact_bbl' GROUP BY ALL ORDER BY ALL
            """).write_csv(str(reports / "source_group_freshness.csv"))
        if historical_only:
            return
        con.read_parquet(str(NYC / "pluto" / "pluto_lots.parquet")).create_view("current_pluto")
        if con.sql("SELECT bbl FROM current_pluto GROUP BY bbl HAVING count(*)>1 LIMIT 1").fetchall():
            raise ValueError("Contemporary reference contains duplicate parcel keys")
        expressions = {
            "building_area": ("bldgarea", "bldgarea", "DOUBLE"),
            "land_area": ("lotarea", "lotarea", "DOUBLE"),
            "year_built": ("yearbuilt", "pluto_yearbuilt", "INTEGER"),
            "alteration_1": ("yearalter1", "yearalter1", "INTEGER"),
            "alteration_2": ("yearalter2", "yearalter2", "INTEGER"),
            "zoning": ("zonedist1", "zonedist1", "VARCHAR"),
            "land_use": ("landuse", "landuse", "INTEGER"),
            "building_class": ("bldgclass", "pluto_bldgclass", "VARCHAR"),
            "residential_units": ("unitsres", "pluto_unitsres", "INTEGER"),
        }
        historical_columns = set(con.table("hist").columns)
        for field in ("numfloors", "builtfar", "residfar", "commfar", "facilfar"):
            if field in historical_columns:
                expressions[field] = (field, field, "DOUBLE")
        queries = []
        for name, (older, current, dtype) in expressions.items():
            deltas = """avg(abs(prior-contemporary)) AS mean_abs_difference,
                       median(abs(prior-contemporary)) AS median_abs_difference,
                       avg(100*abs(prior-contemporary)/nullif(abs(prior),0)) AS mean_abs_pct_from_historical""" if dtype != "VARCHAR" and name != "land_use" else (
                        "NULL AS mean_abs_difference, NULL AS median_abs_difference, NULL AS mean_abs_pct_from_historical"
                       )
            queries.append(f"""
                SELECT '{name}' AS feature, count(*) AS parcel_matches,
                       count(*) FILTER (WHERE prior IS NOT NULL AND contemporary IS NOT NULL) AS compared,
                       count(*) FILTER (WHERE prior <> contemporary) AS differs,
                       count(*) FILTER (WHERE prior IS NULL) AS historical_missing,
                       count(*) FILTER (WHERE contemporary IS NULL) AS contemporary_missing,
                       {deltas}
                FROM (
                    SELECT try_cast(h.{older} AS {dtype}) AS prior,
                           try_cast(p.{current} AS {dtype}) AS contemporary
                    FROM hist h JOIN current_pluto p USING (bbl)
                    WHERE h.join_status='matched_exact_bbl'
                )
            """)
        con.sql(" UNION ALL ".join(queries)).write_csv(str(reports / "historical_development_comparison.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-only", action="store_true",
                        help="Generate historical diagnostics without the Phase 02 contemporary baseline.")
    parser.add_argument("--run-dir", type=Path, help="Read and write evidence in this isolated replay directory.")
    args = parser.parse_args()
    compare(historical_only=args.historical_only, run_dir=args.run_dir)
