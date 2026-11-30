"""Label-free year, borough and freshness diagnostics for historical joins."""
import csv

from src.phase02b import CORE_FIELDS_PRESENT

CORE_FRESHNESS_DAYS = 730
CORE_GROUPS_FRESH = f"building_age BETWEEN 0 AND {CORE_FRESHNESS_DAYS} AND zoning_age BETWEEN 0 AND {CORE_FRESHNESS_DAYS}"


def load_source_ages(con, path):
    con.read_csv(str(path), header=True).create_view("source_vintages")
    if con.sql("""
        SELECT 1 FROM source_vintages GROUP BY release, feature_group HAVING count(*) > 1 LIMIT 1
    """).fetchall():
        raise ValueError("Conflicting feature-group dates in the historical provenance manifest")
    con.execute("""
        CREATE TEMP TABLE core_source_vintages AS
        SELECT release, max(source_reference_date::DATE) FILTER (WHERE feature_group = 'building characteristics')
                            AS building_date,
                        max(source_reference_date::DATE) FILTER (WHERE feature_group = 'zoning')
                            AS zoning_date
        FROM source_vintages GROUP BY release
    """)


def core_scoring_sql(*, include_transaction_id=False):
    identity = "transaction_id, " if include_transaction_id else ""
    return f"""
        SELECT {identity}sale_year, borough_name, property_type, release_id,
               coalesce(({CORE_FIELDS_PRESENT}), false) AS core_fields,
               date_diff('day', v.building_date, sale_date) AS building_age,
               date_diff('day', v.zoning_date, sale_date) AS zoning_age
        FROM matched h LEFT JOIN core_source_vintages v ON h.release_id = v.release
        WHERE join_status = 'matched_exact_bbl'
    """


def collect_diagnostics(con):
    """Summarize the current matched table without selecting any transaction labels."""
    core_scoring = core_scoring_sql()
    queries = {
        "historical_coverage_by_borough": con.sql(f"""
            SELECT sale_year, borough_name, count(*) AS candidates,
                   count(*) FILTER (WHERE join_status = 'matched_exact_bbl') AS matched,
                   count(*) FILTER (WHERE available_at > prediction_timestamp) AS future_matches,
                   count(*) FILTER (WHERE join_status = 'matched_exact_bbl'
                                      AND {CORE_FIELDS_PRESENT}) AS core_fields_present
            FROM matched GROUP BY ALL ORDER BY ALL
        """),
        "historical_age_by_quarter": con.sql("""
            WITH ages AS (
                SELECT sale_year, quarter(sale_date) AS sale_quarter, snapshot_age_days AS reference_age,
                       date_diff('day', CAST(timezone('America/New_York', available_at) AS DATE),
                                 sale_date) AS availability_age
                FROM matched WHERE join_status = 'matched_exact_bbl'
            )
            SELECT sale_year, sale_quarter, count(*) AS matched,
                   median(reference_age) AS median_reference_days,
                   quantile_cont(reference_age, 0.9) AS p90_reference_days,
                   median(availability_age) AS median_availability_days,
                   quantile_cont(availability_age, 0.9) AS p90_availability_days
            FROM ages GROUP BY GROUPING SETS ((sale_year), (sale_year, sale_quarter))
            ORDER BY sale_year, sale_quarter NULLS FIRST
        """),
        "historical_freshness_retention": con.sql(f"""
            WITH scored AS (
                SELECT sale_year, max_days, join_status = 'matched_exact_bbl' AS has_match,
                       has_match AND (max_days IS NULL OR snapshot_age_days <= max_days) AS retained,
                       {CORE_FIELDS_PRESENT} AS core_fields
                FROM matched CROSS JOIN (VALUES (180), (365), (730), (NULL)) AS caps(max_days)
            )
            SELECT sale_year, max_days, count(*) AS candidates,
                   count(*) FILTER (WHERE has_match) AS matched,
                   count(*) FILTER (WHERE retained) AS retained,
                   count(*) FILTER (WHERE has_match AND NOT retained) AS excluded_for_age,
                   count(*) FILTER (WHERE NOT has_match) AS excluded_for_no_match,
                   count(*) FILTER (WHERE retained AND core_fields) AS retained_with_core_fields,
                   count(*) FILTER (WHERE has_match AND NOT retained AND core_fields) AS core_excluded_for_age
            FROM scored GROUP BY ALL ORDER BY sale_year, max_days NULLS LAST
        """),
        "historical_field_specific_core": con.sql(f"""
            WITH scored AS ({core_scoring})
            SELECT sale_year, count(*) AS matched,
                   count(*) FILTER (WHERE core_fields) AS core_before_mask,
                   count(*) FILTER (WHERE core_fields AND (building_age IS NULL OR zoning_age IS NULL))
                       AS core_missing_dynamic_source_date,
                   count(*) FILTER (WHERE core_fields AND {CORE_GROUPS_FRESH}) AS core_after_mask
            FROM scored GROUP BY ALL ORDER BY ALL
        """),
        "historical_core_exclusions": con.sql(f"""
            WITH scored AS ({core_scoring})
            SELECT sale_year, borough_name, property_type, release_id,
                   CASE WHEN NOT core_fields THEN 'missing_original_core'
                        WHEN building_age < 0 OR zoning_age < 0 THEN 'future_group_source'
                        WHEN building_age IS NULL AND zoning_age IS NULL THEN 'both_group_dates_unknown'
                        WHEN building_age IS NULL THEN 'building_date_unknown'
                        WHEN zoning_age IS NULL THEN 'zoning_date_unknown'
                        WHEN building_age > 730 AND zoning_age > 730 THEN 'both_groups_stale'
                        WHEN building_age > 730 THEN 'building_only_stale'
                        WHEN zoning_age > 730 THEN 'zoning_only_stale'
                        ELSE 'complete_after_mask' END AS outcome,
                   count(*) AS transactions
            FROM scored GROUP BY ALL ORDER BY ALL
        """),
        "historical_core_age_sensitivities": con.sql(f"""
            WITH scored AS ({core_scoring})
            SELECT sale_year, borough_name, property_type, max_days,
                   count(*) AS matched,
                   count(*) FILTER (WHERE core_fields) AS complete_before_mask,
                   count(*) FILTER (WHERE core_fields AND building_age BETWEEN 0 AND max_days
                                                      AND zoning_age BETWEEN 0 AND max_days) AS complete_after_mask
            FROM scored CROSS JOIN (VALUES (540), (730), (1095)) AS caps(max_days)
            GROUP BY ALL ORDER BY ALL
        """),
    }
    return {
        name: (query.columns, query.fetchall())
        for name, query in queries.items()
    }


def write_diagnostics(directory, batches):
    for name, (header, _) in batches[0].items():
        destination = directory / f"{name}.csv"
        temporary = destination.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for batch in batches:
                writer.writerows(batch[name][1])
        temporary.replace(destination)
