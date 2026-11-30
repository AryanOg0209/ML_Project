"""Phase 02B development audit and fail-closed historical matching."""
from pathlib import Path

import duckdb

from src.config import DATA_DIR, REPORTS_DIR

NYC = DATA_DIR / "processed" / "nyc"
PHASE = REPORTS_DIR / "phase02b"
PROPERTY_TYPES = {"01": "single_family", "02": "two_family", "03": "three_family"}
CORE_FIELDS_PRESENT = """try_cast(bldgarea AS DOUBLE) > 0
    AND try_cast(lotarea AS DOUBLE) > 0 AND try_cast(yearbuilt AS INTEGER) > 0
    AND try_cast(unitsres AS INTEGER) > 0 AND bldgclass IS NOT NULL AND zonedist1 IS NOT NULL"""


def development_sales(con, directory):
    from src.nyc_access import sales_paths

    files = sales_paths(directory, "train") + sales_paths(directory, "validation")
    dates = con.read_parquet(files, filename=True).project("filename, sale_year, sale_date")
    invalid = dates.filter("""
        sale_year IS DISTINCT FROM try_cast(regexp_extract(replace(filename, chr(92), '/'),
            'year=([0-9]{4})/borough=[^/]+/data.parquet$', 1) AS INTEGER)
        OR sale_year IS NULL OR sale_year NOT BETWEEN 2019 AND 2022
        OR year(try_cast(sale_date AS DATE)) >= 2023
    """).limit(1).fetchall()
    if invalid:
        raise PermissionError("Development partition contains rows outside its permitted years")
    classify_sales(con, files)


def classify_sales(con, files):
    con.read_parquet(files, filename=True, file_row_number=True).create_view("sales_input")
    con.execute("""
        CREATE TEMP TABLE development AS
        WITH classified AS (
            SELECT sha256(regexp_extract(replace(filename, chr(92), '/'),
                              'year=[^/]+/borough=[^/]+/data.parquet$') ||
                              ':' || file_row_number) AS transaction_id,
                   sale_year, borough_name, bbl, try_cast(sale_date AS DATE) AS sale_date,
                   building_class_category, is_condo, is_coop, sale_price,
                   CASE WHEN NOT is_condo AND NOT is_coop THEN
                       CASE left(building_class_category, 2)
                           WHEN '01' THEN 'single_family' WHEN '02' THEN 'two_family'
                           WHEN '03' THEN 'three_family' END END AS property_type
            FROM sales_input
        ), validated AS (
            SELECT *, CASE
                WHEN property_type IS NULL THEN 'outside_primary_scope'
                WHEN sale_date IS NULL OR year(sale_date) <> sale_year THEN 'invalid_sale_date'
                WHEN NOT coalesce(regexp_full_match(bbl, '[1-5][0-9]{9}')
                       AND substr(bbl, 2, 5) <> '00000' AND right(bbl, 4) <> '0000', false)
                     THEN 'invalid_bbl'
                WHEN sale_price IS NULL OR NOT isfinite(sale_price) OR sale_price < 0 THEN 'invalid_price'
                WHEN sale_price < 10000 THEN 'below_preliminary_price_threshold'
                END AS early_reason
            FROM classified
        ), ranked AS (
            SELECT *, row_number() OVER (
                PARTITION BY early_reason, bbl, sale_date, sale_price ORDER BY transaction_id
            ) AS event_rank FROM validated
        )
        SELECT * EXCLUDE (early_reason, event_rank),
               coalesce(early_reason, CASE WHEN event_rank > 1 THEN 'possible_duplicate' END) AS exclusion_reason,
               CASE WHEN sale_price >= 10000 AND isfinite(sale_price) THEN 'candidate_market'
                    WHEN sale_price >= 0 AND isfinite(sale_price) THEN 'uncertain'
                    ELSE 'invalid' END AS transaction_status,
               timezone('America/New_York', sale_date::TIMESTAMP) AS prediction_timestamp
        FROM ranked
    """)
    if con.execute("SELECT count(*) <> count(DISTINCT transaction_id) FROM development").fetchall()[0][0]:
        raise ValueError("Development transaction IDs are not unique")


def historical_join(con):
    """Match verified normalized releases. Missing parcels stay unmatched."""
    if con.execute("""
        SELECT count(*) FROM releases WHERE release_id IS NULL OR available_at IS NULL
            OR reference_date IS NULL OR reference_date > available_at::DATE
            OR NOT coalesce(length(trim(evidence_url)) > 0, false)
    """).fetchall()[0][0]:
        raise ValueError("Snapshot chronology or availability evidence is missing")
    for query in (
        "SELECT 1 FROM releases GROUP BY release_id HAVING count(*) > 1",
        "SELECT 1 FROM releases GROUP BY available_at HAVING count(*) > 1",
        "SELECT 1 FROM parcels GROUP BY release_id, bbl HAVING count(*) > 1",
        """SELECT 1 FROM parcels p LEFT JOIN releases r USING (release_id)
           WHERE r.release_id IS NULL OR NOT coalesce(regexp_full_match(bbl, '[1-5][0-9]{9}')
                AND substr(bbl, 2, 5) <> '00000' AND right(bbl, 4) <> '0000', false)""",
    ):
        if con.execute(query).fetchall():
            raise ValueError("Snapshot manifest or parcel key integrity violation")
    con.execute("""
        CREATE TEMP TABLE matched AS
        SELECT d.*, r.release_id, r.available_at, r.reference_date,
               date_diff('day', r.reference_date, d.sale_date) AS snapshot_age_days,
               CASE WHEN r.release_id IS NULL THEN 'no_prior_snapshot'
                    WHEN p.bbl IS NULL THEN 'unmatched_parcel'
                    ELSE 'matched_exact_bbl' END AS join_status,
               p.* EXCLUDE (release_id, bbl)
        FROM (SELECT * FROM development WHERE exclusion_reason IS NULL) d
        ASOF LEFT JOIN releases r ON d.prediction_timestamp >= r.available_at
        LEFT JOIN parcels p ON r.release_id=p.release_id AND d.bbl=p.bbl
    """)
    if con.execute("""
        SELECT (SELECT count(*) FROM development WHERE exclusion_reason IS NULL) <> count(*)
               OR count(*) <> count(DISTINCT transaction_id)
               OR count(*) FILTER (WHERE available_at > prediction_timestamp) > 0 FROM matched
    """).fetchall()[0][0]:
        raise ValueError("Historical join violated cardinality or chronology")


def audit():
    PHASE.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={"memory_limit": "256MB", "threads": 2, "preserve_insertion_order": False}) as con:
        development_sales(con, NYC / "sales")
        con.read_parquet(str(NYC / "integrated_sales.parquet")).create_view("provisional")
        queries = {
            "raw_inventory": """SELECT sale_year, borough_name, count(*) AS raw_rows FROM development
                                 GROUP BY ALL ORDER BY ALL""",
            "cohort_breakdown": """SELECT sale_year, borough_name, coalesce(property_type,
                    CASE WHEN is_condo THEN 'condominium' WHEN is_coop THEN 'cooperative'
                         ELSE 'other' END) AS cohort, count(*) AS records
                    FROM development GROUP BY ALL ORDER BY ALL""",
            "eligibility_counts": """SELECT sale_year, borough_name, property_type,
                    coalesce(exclusion_reason, 'pre_historical_candidate') AS primary_reason,
                    transaction_status, count(*) AS records FROM development GROUP BY ALL ORDER BY ALL""",
            "threshold_sensitivity": """SELECT cutoff, count(*) AS records,
                    quantile_cont(sale_price, 0.1) AS p10, median(sale_price) AS median,
                    quantile_cont(sale_price, 0.9) AS p90
                    FROM development CROSS JOIN (VALUES (1),(1000),(5000),(10000),(25000)) t(cutoff)
                    WHERE property_type IS NOT NULL AND isfinite(sale_price) AND sale_price>=cutoff
                    GROUP BY cutoff ORDER BY cutoff""",
            "provisional_exposure": """SELECT sale_year, borough_name, is_one_to_three_family,
                    count(*) AS records, count(*) FILTER (WHERE pluto_matched) AS future_snapshot_matches,
                    count(*) FILTER (WHERE mortgage_survey_date=try_cast(sale_date AS DATE)) AS same_day_macro
                    FROM provisional WHERE sale_year BETWEEN 2019 AND 2022 GROUP BY ALL ORDER BY ALL""",
            "repeated_parcels": """SELECT count(*) AS distinct_parcels,
                    count(*) FILTER (WHERE dates>1) AS parcels_with_multiple_sale_dates FROM (
                    SELECT bbl, count(DISTINCT sale_date) AS dates FROM development
                    WHERE exclusion_reason IS NULL GROUP BY bbl)""",
        }
        for name, query in queries.items():
            con.sql(query).write_csv(str(PHASE / f"{name}.csv"))
        stages = ["outside_primary_scope", "invalid_sale_date", "invalid_bbl", "invalid_price",
                  "below_preliminary_price_threshold", "possible_duplicate"]
        counts = dict(con.execute("SELECT exclusion_reason, count(*) FROM development GROUP BY 1").fetchall())
        remaining = sum(counts.values())
        import csv
        with (PHASE / "development_waterfall.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["stage", "previous_rows", "excluded_rows", "surviving_rows"])
            for stage in stages:
                excluded = counts.get(stage, 0)
                writer.writerow([stage, remaining, excluded, remaining - excluded])
                remaining -= excluded
        if remaining != counts.get(None, 0):
            raise ValueError("Development waterfall failed to reconcile")
        print(f"Development pre-historical candidates: {remaining:,}")


if __name__ == "__main__":
    audit()
