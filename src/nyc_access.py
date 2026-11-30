"""NYC data access boundaries for ordinary and restricted operations."""
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

ROLES = {"train": (2019, 2020, 2021), "validation": (2022,),
         "calibration": (2023,), "final": (2024,)}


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
        if len(partition) != 5 or any(not p.resolve().is_relative_to(folder) for p in partition):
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


def historical_inventory(con, restricted_root, reports):
    """Apply fixed historical checks to held-out cohorts and expose counts only."""
    from src.phase02b import historical_join

    rows = []
    for role in ("calibration", "final"):
        con.execute("DROP TABLE IF EXISTS matched")
        con.execute("DROP TABLE IF EXISTS development")
        source = restricted_root / role / "features" / "cohort.parquet"
        con.execute("""
            CREATE TEMP TABLE development AS
            SELECT transaction_id, bbl, sale_date, sale_year, NULL::VARCHAR AS exclusion_reason,
                   timezone('America/New_York', sale_date::TIMESTAMP) AS prediction_timestamp
            FROM read_parquet(?)
        """, [str(source)])
        historical_join(con)
        rows.extend((role, *row) for row in con.sql("""
            SELECT sale_year, count(*) AS candidates,
                   count(*) FILTER (WHERE join_status='matched_exact_bbl') AS matched,
                   count(*) FILTER (WHERE available_at > prediction_timestamp) AS future_matches,
                   count(*) FILTER (WHERE join_status='matched_exact_bbl'
                       AND try_cast(bldgarea AS DOUBLE)>0 AND try_cast(lotarea AS DOUBLE)>0
                       AND try_cast(yearbuilt AS INTEGER)>0 AND try_cast(unitsres AS INTEGER)>0
                       AND bldgclass IS NOT NULL AND zonedist1 IS NOT NULL) AS core_fields_present
            FROM matched GROUP BY sale_year ORDER BY sale_year
        """).fetchall())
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
                ("features", "transaction_id, bbl, sale_date, sale_year, borough_name, property_type"),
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
