"""NYC data access boundaries for ordinary and restricted operations."""
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

ROLES = {"train": (2019, 2020, 2021), "validation": (2022,),
         "calibration": (2023,), "final": (2024,)}
RESTRICTED_FEATURES = ("transaction_id", "bbl", "sale_date", "sale_year",
                       "borough_name", "property_type")


def sales_paths(directory, role):
    """Ordinary loading permits training and validation partitions only."""
    if role not in ("train", "validation"):
        raise PermissionError(f"Ordinary NYC loader cannot access {role}")
    return _partition_paths(directory, role)


def _partition_paths(directory, role):
    root = Path(directory).resolve()
    files = []
    for year in ROLES[role]:
        folder = root / f"year={year}"
        partition = sorted(folder.glob("borough=*/data.parquet"))
        if len(partition) != 5 or any(not p.is_file() or p.resolve() != p for p in partition):
            raise ValueError(f"Invalid source partition for {year}")
        files.extend(map(str, partition))
    return files


def aggregate_inventory(directory, reports):
    """Restricted operational path. The only outputs are aggregate counts and hashes."""
    import duckdb
    from src.phase02b import classify_sales

    reports.mkdir(parents=True, exist_ok=True)
    counts = []
    inventory = []
    stages = ("outside_primary_scope", "invalid_sale_date", "invalid_bbl", "invalid_price",
              "below_preliminary_price_threshold", "possible_duplicate")
    for role, years in ROLES.items():
        paths = _partition_paths(directory, role)
        with duckdb.connect(config={"memory_limit": "256MB", "threads": 2}) as con:
            classify_sales(con, paths)
            rows = con.sql("SELECT sale_year, exclusion_reason, count(*) FROM development GROUP BY ALL").fetchall()
        if {year for year, _, _ in rows} != set(years):
            raise ValueError(f"Unexpected sale years in {role}")
        for year in years:
            reasons = {reason: count for y, reason, count in rows if y == year}
            remaining = sum(reasons.values())
            for stage in stages:
                excluded = reasons.get(stage, 0)
                counts.append((role, year, stage, remaining, excluded, remaining - excluded))
                remaining -= excluded
            if remaining != reasons.get(None, 0):
                raise ValueError("Inventory did not reconcile")
        for file in paths:
            path = Path(file)
            with path.open("rb") as stream:
                inventory.append((role, path.relative_to(directory).as_posix(),
                                  path.stat().st_size, file_digest(stream, "sha256").hexdigest()))
    outputs = (
        ("restricted_waterfall.csv", ("role","year","stage","previous","excluded","surviving"), counts),
        ("partition_integrity.csv", ("role","path","bytes","sha256"), inventory),
    )
    for name, columns, rows in outputs:
        path = reports / name
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)
        temporary.replace(path)
    with (reports / "restricted_access_log.csv").open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()},frozen_eligibility_aggregate,2019-2024\n")


def restricted_features(con, restricted_root, role):
    """Open the frozen feature store for an operational audit with no target access."""
    if role not in ("calibration", "final"):
        raise ValueError(f"Unknown restricted feature role: {role}")
    source = restricted_root.resolve() / role / "features" / "cohort.parquet"
    if not source.is_file() or source.resolve() != source:
        raise ValueError(f"Missing or redirected restricted feature store for {role}")
    features = con.read_parquet(str(source))
    if set(features.columns) != set(RESTRICTED_FEATURES):
        raise ValueError(f"Unexpected columns in restricted feature store for {role}")
    year, = ROLES[role]
    if features.filter(f"""sale_year IS DISTINCT FROM {year}
                           OR year(try_cast(sale_date AS DATE)) IS DISTINCT FROM {year}
                           OR borough_name IS NULL OR property_type IS NULL
                           OR transaction_id IS NULL""").limit(1).fetchall():
        raise ValueError(f"Unexpected metadata in restricted feature store for {role}")
    return features


def historical_inventory(con, restricted_root, reports, include_development=False):
    """Apply fixed historical checks to held-out cohorts and expose counts only."""
    from src.phase02b import CORE_FIELDS_PRESENT, PHASE, historical_join
    from src.phase02b_coverage import collect_diagnostics, load_source_ages, write_diagnostics

    diagnostics = []
    if include_development:
        load_source_ages(con, PHASE / "documented_source_vintages.csv")
        diagnostics.append(collect_diagnostics(con))
    rows = []
    for role in ("calibration", "final"):
        con.execute("DROP TABLE IF EXISTS matched")
        con.execute("DROP TABLE IF EXISTS development")
        features = restricted_features(con, restricted_root, role)
        features.project("""*, NULL::VARCHAR AS exclusion_reason,
            timezone('America/New_York', sale_date::TIMESTAMP) AS prediction_timestamp
        """).create_view("development")
        historical_join(con)
        rows.extend((role, *row) for row in con.sql(f"""
            SELECT sale_year, count(*) AS candidates,
                   count(*) FILTER (WHERE join_status='matched_exact_bbl') AS matched,
                   count(*) FILTER (WHERE available_at > prediction_timestamp) AS future_matches,
                   count(*) FILTER (WHERE join_status='matched_exact_bbl'
                                      AND {CORE_FIELDS_PRESENT}) AS core_fields_present
            FROM matched GROUP BY sale_year ORDER BY sale_year
        """).fetchall())
        if include_development:
            diagnostics.append(collect_diagnostics(con))
        con.execute("DROP VIEW development")
    if include_development:
        write_diagnostics(reports, diagnostics)
    path = reports / "restricted_historical_counts.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("role","year","candidates","matched","future_matches","core_fields_present"))
        writer.writerows(rows)
    temporary.replace(path)
    with (reports / "restricted_access_log.csv").open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()},historical_integrity_aggregate,2023-2024\n")


def materialize_restricted(sales_directory, restricted_root, reports):
    """Restricted ingestion writes features and targets to separate local stores."""
    import duckdb
    from src.phase02b import classify_sales

    inventory = []
    for role in ("calibration", "final"):
        with duckdb.connect(config={"memory_limit": "256MB", "threads": 2}) as con:
            classify_sales(con, _partition_paths(sales_directory, role))
            years = con.sql("SELECT DISTINCT sale_year FROM development").fetchall()
            if years != [(ROLES[role][0],)]:
                raise ValueError(f"Unexpected years in {role}")
            for kind, selection in (
                ("features", ", ".join(RESTRICTED_FEATURES)),
                ("targets", "transaction_id, sale_price"),
            ):
                folder = restricted_root / role / kind
                folder.mkdir(parents=True, exist_ok=True)
                destination = folder / "cohort.parquet"
                tmp = destination.with_suffix(".tmp.parquet")
                relation = con.sql(f"""SELECT {selection} FROM development
                                      WHERE exclusion_reason IS NULL ORDER BY transaction_id""")
                count = relation.count("*").fetchall()[0][0]
                relation.write_parquet(str(tmp))
                tmp.replace(destination)
                with destination.open("rb") as stream:
                    inventory.append((role, kind, destination.relative_to(restricted_root).as_posix(),
                                      count, file_digest(stream, "sha256").hexdigest()))
    with (reports / "restricted_cohort_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("role","kind","restricted_path","rows","sha256"))
        writer.writerows(inventory)
    with (reports / "restricted_access_log.csv").open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()},partition_materialization,2023-2024\n")


if __name__ == "__main__":
    from src.phase02b import NYC, PHASE

    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize-restricted", action="store_true")
    args = parser.parse_args()
    if args.materialize_restricted:
        materialize_restricted(NYC / "sales", NYC / "restricted", PHASE)
    else:
        aggregate_inventory(NYC / "sales", PHASE)
