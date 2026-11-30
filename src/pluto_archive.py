"""Validate manually acquired PLUTO data, then resume development matching."""
import argparse
import csv
from datetime import date, datetime, timezone
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from zipfile import ZipFile

import duckdb

from src.config import DATA_DIR
from src.phase02b import NYC, PHASE, development_sales, historical_join

RAW = DATA_DIR / "raw" / "nyc" / "pluto" / "historical"
FIELDS = ("lotarea", "bldgarea", "yearbuilt", "yearalter1", "yearalter2",
          "zonedist1", "landuse", "bldgclass", "unitsres", "unitstotal", "numfloors",
          "builtfar", "residfar", "commfar", "facilfar")


def valid_bbl(bbl):
    return bool(re.fullmatch(r"[1-5]\d{9}", bbl, re.ASCII) and bbl[1:6] != "00000" and bbl[6:] != "0000")


def validate_archive(path, release, expected_invalid_bbl=0):
    keys = set()
    schemas = {}
    invalid = 0
    with ZipFile(path) as archive:
        members = [m for m in archive.infolist() if m.filename.lower().endswith(".csv")]
        for member in members:
            with archive.open(member) as stream:
                reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", errors="strict"))
                names = {name.strip().lower(): name for name in reader.fieldnames or ()}
                if not {"bbl", "lotarea", "bldgarea"}.issubset(names):
                    continue
                if len(names) != len(reader.fieldnames):
                    raise ValueError(f"Duplicate CSV headers in {member.filename}")
                schemas[member.filename] = sorted(names)
                for row in reader:
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError(f"Malformed row in {member.filename}")
                    bbl = re.sub(r"\.0+$", "", row[names["bbl"]].strip())
                    if not valid_bbl(bbl):
                        invalid += 1
                        if invalid > expected_invalid_bbl:
                            raise ValueError(f"Invalid BBL at {member.filename}:{reader.line_num}")
                        continue
                    if bbl in keys:
                        raise ValueError(f"Duplicate BBL {bbl}")
                    keys.add(bbl)
                    if "version" in names and row[names["version"]].strip().lower().replace("_", ".") != release.lower():
                        raise ValueError(f"Wrong release version in {member.filename}")
    if invalid != expected_invalid_bbl:
        raise ValueError("Invalid BBL count differs from the reviewed exception count")
    if not keys or {k[0] for k in keys} != set("12345"):
        raise ValueError("Expected complete citywide tax-lot CSV data")
    return len(keys), schemas


def validate_provenance(record):
    source = urlsplit(record["download_url"])
    evidence = urlsplit(record["evidence_url"])
    official = {"www.nyc.gov", "www1.nyc.gov", "s-media.nyc.gov", "data.cityofnewyork.us"}
    if source.scheme != "https" or source.hostname not in official:
        raise ValueError("Historical source must identify the original NYC publisher")
    if evidence.scheme != "https" or evidence.hostname not in official | {"web.archive.org", "github.com"}:
        raise ValueError("Availability evidence must identify an approved publisher or archive")
    available = datetime.fromisoformat(record["verified_available_at"])
    reference = date.fromisoformat(record["reference_date"])
    if available.utcoffset() is None or reference > available.date():
        raise ValueError("Availability needs explicit time zone and valid chronology")
    if evidence.hostname == "web.archive.org":
        capture = re.match(r"/web/(\d{14})", evidence.path)
        if not capture:
            raise ValueError("Availability evidence must identify a dated capture")
        captured_at = datetime.strptime(capture[1], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        if available < captured_at:
            raise ValueError("Availability precedes the only documented evidence")
    return available, reference


def resume(raw, manifest, output, restricted_inventory=False, *, reports=None):
    records = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not records:
        raise ValueError("No releases with reviewed publication evidence")
    reports = PHASE if reports is None else reports
    filenames = set()
    for record in records:
        filename = record["filename"]
        if Path(filename).name != filename or not re.fullmatch(r"\d{2}v\d+(?:\.\d+)?", record["release_id"]):
            raise ValueError("Invalid filename or release ID")
        if filename in filenames:
            raise ValueError(f"Duplicate manifest filename: {filename}")
        filenames.add(filename)
        validate_provenance(record)
    missing = sorted(filename for filename in filenames if not (raw / filename).is_file())
    if missing:
        raise FileNotFoundError(f"Historical archives absent from {raw}: {', '.join(missing)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.parquet")
    inventory = []
    with duckdb.connect(config={"memory_limit":"384MB", "threads":2}) as con:
        con.execute("CREATE TABLE releases(release_id VARCHAR, available_at TIMESTAMPTZ, reference_date DATE, evidence_url VARCHAR)")
        columns = ", ".join(f"{field} VARCHAR" for field in FIELDS)
        con.execute(f"CREATE TABLE parcels(release_id VARCHAR, bbl VARCHAR, {columns})")
        for record in records:
            release, filename = record["release_id"], record["filename"]
            path = raw / filename
            available, reference = validate_provenance(record)
            if "size_bytes" in record and path.stat().st_size != record["size_bytes"]:
                raise ValueError(f"Size mismatch for {filename}")
            with path.open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
            if digest != record["sha256"]:
                raise ValueError(f"Checksum mismatch for {filename}")
            invalid = record.get("expected_invalid_bbl", 0)
            con.execute("INSERT INTO releases VALUES (?, ?, ?, ?)", [release, available, reference, record["evidence_url"]])
            cache = output.parent / "normalized"
            cache.mkdir(exist_ok=True)
            key = sha256(repr((1, digest, release, invalid, FIELDS)).encode()).hexdigest()
            parquet = cache / f"{key}.parquet"
            metadata = cache / f"{key}.json"
            if not metadata.exists() or not parquet.exists():
                normalize_archive(con, path, release, invalid, parquet, metadata)
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if "usable_parcels" in record and info["usable_parcels"] != record["usable_parcels"]:
                raise ValueError(f"Parcel count differs from the reviewed dataset for {release}")
            if "schema" in record and info["schema"] != record["schema"]:
                raise ValueError(f"CSV schema differs from the reviewed dataset for {release}")
            with parquet.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != info["normalized_sha256"]:
                    raise ValueError(f"Cached parcel data is corrupt for {release}")
            con.execute("INSERT INTO parcels SELECT * FROM read_parquet(?)", [str(parquet)])
            inventory.append({**record, "size_bytes": path.stat().st_size, **info})
        development_sales(con, NYC / "sales")
        historical_join(con)
        con.sql("SELECT * EXCLUDE(sale_price) FROM matched ORDER BY transaction_id").write_parquet(str(temporary))
        if restricted_inventory:
            from src.nyc_access import historical_inventory
            historical_inventory(con, NYC / "restricted", reports, include_development=True)
    temporary.replace(output)
    manifest_output = reports / "validated_local_archives.json"
    manifest_tmp = manifest_output.with_suffix(".tmp")
    manifest_tmp.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    manifest_tmp.replace(manifest_output)


def normalize_archive(con, path, release, invalid, parquet, metadata):
    count, schemas = validate_archive(path, release, invalid)
    con.execute("CREATE OR REPLACE TEMP TABLE one_release AS SELECT * FROM parcels LIMIT 0")
    with ZipFile(path) as archive:
        for member, schema in schemas.items():
            with archive.open(member) as stream:
                reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
                names = {name.strip().lower():name for name in reader.fieldnames}
                chunks = []
                for row in reader:
                    bbl = re.sub(r"\.0+$", "", row[names["bbl"]].strip())
                    if not valid_bbl(bbl):
                        continue
                    chunks.append((release, bbl, *(row[names[f]].strip() or None if f in names else None for f in FIELDS)))
                    if len(chunks)==8192:
                        insert_parcels(con, chunks, "one_release")
                        chunks.clear()
                if chunks:
                    insert_parcels(con, chunks, "one_release")
    tmp_parquet = parquet.with_suffix(".tmp.parquet")
    con.sql("SELECT * FROM one_release ORDER BY bbl").write_parquet(str(tmp_parquet))
    con.execute("DROP TABLE one_release")
    with tmp_parquet.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    info = {"rows": count + invalid, "usable_parcels": count, "invalid_bbl_excluded": invalid,
            "schema": schemas, "normalized_sha256": checksum}
    tmp_info = metadata.with_suffix(".tmp")
    tmp_info.write_text(json.dumps(info), encoding="utf-8")
    tmp_parquet.replace(parquet)
    tmp_info.replace(metadata)


def insert_parcels(con, rows, table_name):
    import pyarrow as pa
    table = pa.Table.from_arrays([pa.array(values,type=pa.string()) for values in zip(*rows)],
                                 names=["release_id","bbl",*FIELDS])
    con.register("parcel_batch",table)
    try:
        con.execute(f"INSERT INTO {table_name} SELECT * FROM parcel_batch")
    finally:
        con.unregister("parcel_batch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--restricted-inventory", action="store_true")
    parser.add_argument("--run-dir", type=Path,
                        help="Write this replay's output, normalization cache and reports to a separate directory.")
    args = parser.parse_args()
    directory = args.run_dir or NYC / "phase02b"
    resume(RAW, args.manifest, directory / "historical_development.parquet",
           restricted_inventory=args.restricted_inventory, reports=args.run_dir)
