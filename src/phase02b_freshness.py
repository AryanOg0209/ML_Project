"""Compare record caps and field-level masking on historical development matches."""
import argparse
from pathlib import Path

import duckdb

from src.phase02b import PHASE

GROUP_FIELDS = {
    "parcel geometry": {"lotarea": "positive"},
    "construction year": {"yearbuilt": "year"},
    "building characteristics": {"bldgarea": "positive", "unitsres": "positive", "numfloors": "positive",
                                 "bldgclass": "category", "yearalter1": "year", "yearalter2": "year"},
    "zoning": {"zonedist1": "category", "residfar": "nonnegative", "commfar": "nonnegative",
               "facilfar": "nonnegative"},
}


def profile(con):
    """Return aggregate field coverage under each policy by development year and borough."""
    scans = []
    for group, fields in GROUP_FIELDS.items():
        for field, kind in fields.items():
            number = f"try_cast(h.{field} AS DOUBLE)"
            valid = {
                "positive": f"isfinite({number}) AND {number} > 0",
                "year": f"{number} BETWEEN 1 AND year(h.sale_date)",
                "category": f"nullif(trim(h.{field}::VARCHAR), '') IS NOT NULL",
                "nonnegative": f"isfinite({number}) AND {number} >= 0",
            }[kind]
            source = "building characteristics" if group == "construction year" else group
            scans.append(f"""
                SELECT h.sale_year, h.borough_name, h.snapshot_age_days, '{group}' AS feature_group,
                       '{field}' AS feature, coalesce(({valid}), false) AS source_value_usable,
                       date_diff('day', v.source_reference_date, h.sale_date) AS field_age
                FROM hist h LEFT JOIN vintages v ON h.release_id = v.release
                    AND v.feature_group = '{source}'
                WHERE h.join_status = 'matched_exact_bbl'
            """)
    return con.sql(f"""
        WITH fields AS ({" UNION ALL ".join(scans)}), policy_rows AS (
            SELECT *, max_days IS NULL OR snapshot_age_days <= max_days AS keep_record,
                policy <> 'field_specific' OR feature_group IN ('parcel geometry', 'construction year')
                    OR coalesce(field_age BETWEEN 0 AND 730, false) AS keep_value
            FROM fields CROSS JOIN (VALUES ('180_days', 180), ('365_days', 365), ('730_days', 730),
                ('unrestricted', NULL), ('field_specific', NULL)) AS policies(policy, max_days)
        )
        SELECT policy, sale_year, borough_name, feature_group, feature,
               count(*) AS matched_records, count(*) FILTER (WHERE keep_record) AS retained,
               count(*) FILTER (WHERE NOT keep_record) AS excluded_for_age,
               count(*) FILTER (WHERE keep_record AND NOT source_value_usable) AS missing_or_invalid,
               count(*) FILTER (WHERE keep_record AND source_value_usable AND NOT keep_value) AS masked_for_freshness,
               count(*) FILTER (WHERE keep_record AND source_value_usable AND keep_value) AS usable,
               count(*) FILTER (WHERE keep_record AND field_age IS NULL) AS missing_field_age,
               median(field_age) FILTER (WHERE keep_record) AS median_field_age_days,
               quantile_cont(field_age, 0.9) FILTER (WHERE keep_record) AS p90_field_age_days
        FROM policy_rows GROUP BY ALL ORDER BY ALL
    """)


def run(history, output, vintages):
    with duckdb.connect(config={"memory_limit": "256MB", "threads": 2}) as con:
        historical = con.read_parquet(str(history))
        if "sale_price" in historical.columns or historical.filter(
            "sale_year IS NULL OR sale_year NOT BETWEEN 2019 AND 2022"
        ).limit(1).fetchall():
            raise ValueError("Freshness profiling requires label-free 2019–2022 development matches")
        historical.create_view("hist")
        con.read_csv(str(vintages), header=True).project(
            "release, feature_group, source_reference_date::DATE AS source_reference_date"
        ).create_view("vintages")
        if con.sql("""
            SELECT 1 FROM vintages GROUP BY release, feature_group HAVING count(*) > 1 LIMIT 1
        """).fetchall():
            raise ValueError("Duplicate field provenance for the same release and feature group")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp")
        profile(con).write_csv(str(temporary))
        temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.history, args.output, PHASE / "documented_source_vintages.csv")
