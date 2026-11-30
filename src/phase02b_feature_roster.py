"""Audit the proposed roster on label-free historical development transactions."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from hashlib import file_digest
import io
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import duckdb

from src.phase02b import PHASE
from src.pluto_archive import RAW

PLUTO = (
    ("lotarea", "Lot area", "lotarea", "positive"),
    ("bldgarea", "Gross building floor area", "bldgarea", "positive"),
    ("residential_floor_share", "Residential fraction of building floor area", "resarea / bldgarea", "derived"),
    ("lotfront", "Lot frontage", "lotfront", "positive"),
    ("lotdepth", "Lot depth", "lotdepth", "positive"),
    ("bldgfront", "Building frontage", "bldgfront", "positive"),
    ("bldgdepth", "Building depth", "bldgdepth", "positive"),
    ("numbldgs", "Number of buildings on the lot", "numbldgs", "positive"),
    ("numfloors", "Number of floors", "numfloors", "positive"),
    ("unitsres", "Residential unit count", "unitsres", "positive"),
    ("bldgclass", "Historical building class", "bldgclass", "category"),
    ("yearbuilt", "Construction year", "yearbuilt", "year"),
    ("alteration_age", "Years since latest observed alteration", "sale_year - max(valid yearalter1, yearalter2)", "derived"),
    ("ext", "Extension or garage code", "ext", "category"),
    ("proxcode", "Building proximity to adjoining buildings", "proxcode", "category"),
    ("irrlotcode", "Irregular lot status", "irrlotcode", "category"),
    ("lottype", "Lot type", "lottype", "category"),
    ("bsmtcode", "Basement type", "bsmtcode", "category"),
    ("easements", "Number of easements", "easements", "nonnegative"),
    ("zonedist1", "Primary zoning district", "zonedist1", "category"),
    ("landuse", "Land use category", "landuse", "category"),
    ("residfar", "Allowable residential floor-area ratio", "residfar", "nonnegative"),
    ("commfar", "Allowable commercial floor-area ratio", "commfar", "nonnegative"),
    ("facilfar", "Allowable community facility floor-area ratio", "facilfar", "nonnegative"),
    ("histdist", "Historic district designation", "histdist", "category"),
    ("landmark", "Individual landmark designation", "landmark", "category"),
    ("splitzone", "Lot split across zoning districts", "splitzone", "category"),
    ("overlay1", "Primary commercial overlay", "overlay1", "category"),
    ("ltdheight", "Limited-height district", "ltdheight", "category"),
    ("latitude", "Parcel centroid latitude", "latitude", "latitude"),
    ("longitude", "Parcel centroid longitude", "longitude", "longitude"),
)
LION = "https://www.nyc.gov/content/planning/pages/resources/datasets/lion"
PARKS = "https://data.cityofnewyork.us/Recreation/Parks-Properties/enfh-gkve"
SALES = "https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page"
PROPOSED = (
    ("street_width", LION, "StreetWidth_Min for nearest eligible street", "Street geometry"),
    ("street_class", LION, "Functional class for nearest eligible street", "Street function"),
    ("intersection_density", LION, "Walkable intersections within a 1 km buffer / land area", "Network density"),
    ("shore_distance", LION, "Distance to the nearest mapped shoreline segment", "Waterfront accessibility"),
    ("park_distance", PARKS, "Distance to nearest open public park polygon", "Park accessibility"),
    ("park_area_1km", PARKS, "Area of open park polygons intersecting a 1 km buffer", "Nearby park provision"),
    ("elementary_school_distance", "https://nces.ed.gov/programs/edge/geographic/schoollocations",
     "Distance to nearest operational public elementary school", "School accessibility"),
    ("hospital_distance", "https://health.data.ny.gov/Health/Health-Facility-General-Information/vn5v-hh5r",
     "Distance to nearest operational acute hospital", "Hospital accessibility"),
    ("subway_distance", "https://data.mytransit.nyc.s3.amazonaws.com/README.HTML",
     "Distance to nearest active MTA subway complex", "Subway accessibility"),
    ("prior_sale_count", SALES, "Count of publicly observable matching sales in preceding 365 days", "Market liquidity"),
    ("prior_median_price", SALES, "Median publicly observable matching sale price in preceding 365 days", "Local price level"),
    ("prior_price_sqft_iqr", SALES, "IQR of observable earlier sale prices divided by then-known area", "Local price dispersion"),
    ("prior_median_change", SALES, "Percent difference of medians in last two observable 180-day windows", "Local price trend"),
)
COUNTY = dict(zip("12345", ("061", "005", "047", "081", "085")))
ACS_DATE = date(2022, 12, 9)


def rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load_parcels(record, wanted, *, extra_fields=(), require_all=True):
    path = RAW / record["filename"]
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Checksum mismatch for {path.name}")
    selected = {name for name, _, _, _ in PLUTO} | {"resarea", "yearalter1", "yearalter2", "bct2020"} | set(extra_fields)
    found = {}
    with ZipFile(path) as archive:
        for member, expected in record["schema"].items():
            with archive.open(member) as binary:
                reader = csv.reader(io.TextIOWrapper(binary, encoding="utf-8-sig"))
                columns = {value.strip().lower(): i for i, value in enumerate(next(reader))}
                if sorted(columns) != expected:
                    raise ValueError(f"Schema mismatch for {member}")
                indices = {field: columns[field] for field in selected & columns.keys()}
                for row in reader:
                    bbl = row[columns["bbl"]].split(".", 1)[0].strip()
                    if bbl in wanted:
                        if bbl in found:
                            raise ValueError(f"Duplicate PLUTO row for {bbl}")
                        found[bbl] = {field: row[index].strip() or None for field, index in indices.items()}
    if require_all and found.keys() != wanted:
        raise ValueError(f"Historical match cannot be reconciled to {path.name}")
    return found


def property_value(field, kind, raw, sale_day):
    if kind == "category":
        return raw.get(field)
    if field == "residential_floor_share":
        gross, residential = (number(raw.get(name)) for name in ("bldgarea", "resarea"))
        return residential / gross if gross and residential is not None and 0 <= residential <= gross else None
    if field == "alteration_age":
        years = [number(raw.get(name)) for name in ("yearalter1", "yearalter2")]
        observed = [year for year in years if year is not None and 0 < year <= sale_day.year]
        return sale_day.year - max(observed) if observed else None
    value = number(raw.get(field))
    if value is None:
        return None
    low, high = {
        "positive": (1e-12, math.inf), "nonnegative": (0, math.inf),
        "year": (1, sale_day.year), "latitude": (40.4, 41), "longitude": (-74.3, -73.65),
    }[kind]
    return value if low <= value <= high else None


def census_values(features, geoids):
    source_manifest = {row["table"]: row for row in rows(PHASE / "acs2021_source_manifest.csv")}
    tables = {}
    result = {}
    for spec in features:
        codes = re.findall(r"(B\d{5})_(\d{3})E", spec["calculation"])
        table = codes[0][0]
        if table not in tables:
            source = source_manifest[table]
            path = Path(source["local_source"])
            with path.open("rb") as handle:
                if file_digest(handle, "sha256").hexdigest() != source["sha256"]:
                    raise ValueError(f"ACS checksum mismatch for {table}")
            tables[table] = {row["GEO_ID"][9:]: row for row in rows(path, "|")
                             if row["GEO_ID"].startswith("1400000US") and row["GEO_ID"][9:] in geoids}
        column_names = [f"{table}_E{code}" for _, code in codes]
        ratio = "/" in spec["calculation"]
        density = spec["feature"] == "tract_housing_density"
        if density:
            source = source_manifest["2021 Gazetteer"]
            path = Path(source["local_source"])
            with path.open("rb") as handle:
                if file_digest(handle, "sha256").hexdigest() != source["sha256"]:
                    raise ValueError("Gazetteer checksum mismatch")
            land = {row["GEOID"]: float(row["ALAND"]) / 1e6
                    for row in rows(path, "\t") if row["GEOID"] in geoids}
        values = {}
        for geoid, row in tables[table].items():
            raw = [number(row[code]) for code in column_names]
            if any(value is None or value < 0 for value in raw):
                continue
            if ratio:
                denominator = land.get(geoid) if density else raw.pop()
                if not denominator:
                    continue
                value = sum(raw) / denominator
                if spec["units"] == "share" and value > 1:
                    continue
            else:
                value = raw[0]
                if value <= 0:
                    continue
            values[geoid] = value
        result[spec["feature"]] = values
    return result


def run(history, output, manifest, scope):
    with duckdb.connect() as con:
        hist = con.read_parquet(str(history))
        if "sale_price" in hist.columns or hist.filter(
            "sale_year IS NULL OR sale_year NOT BETWEEN 2019 AND 2022 OR available_at > prediction_timestamp"
        ).limit(1).fetchall():
            raise ValueError("Roster profiling requires valid label-free development history")
        hist.create_view("historical_transactions")
        transactions = con.sql("""
            SELECT release_id, bbl, sale_date FROM historical_transactions
            WHERE join_status = 'matched_exact_bbl' ORDER BY transaction_id
        """).fetchall()
    if not transactions:
        raise ValueError("No historical transactions to audit")
    releases = {record["release_id"]: record for record in json.loads(manifest.read_text(encoding="utf-8"))}
    wanted = defaultdict(set)
    for release, bbl, _ in transactions:
        wanted[release].add(bbl)
    parcel_data = {release: load_parcels(releases[release], keys) for release, keys in wanted.items()}
    census_specs = list(rows(PHASE / "acs2021_feasibility_profile.csv"))
    census_window = sum(sale_day >= ACS_DATE for _, _, sale_day in transactions)
    vectors = {field: [] for field, *_ in PLUTO}
    geographies = []
    for release, bbl, sale_day in transactions:
        parcel = parcel_data[release][bbl]
        for field, _, _, kind in PLUTO:
            vectors[field].append(property_value(field, kind, parcel, sale_day))
        tract = parcel.get("bct2020") or ""
        geographies.append("36" + COUNTY[bbl[0]] + tract[1:]
                           if sale_day >= ACS_DATE and tract.isdigit() and len(tract) == 7 and tract[0] == bbl[0] else None)
    census = census_values(census_specs, set(filter(None, geographies)))
    headers = ("feature", "source", "field_or_formula", "meaning", "point_in_time_rule", "dependencies",
               "leakage_or_redundancy", "cohort", "transactions", "window_transactions",
               "usable", "missing_in_window", "distinct", "most_frequent_count", "exact_duplicate_of", "verdict")
    specifications = []
    nyc = "https://www.nyc.gov/content/planning/pages/resources/datasets/mappluto-pluto-change"
    for field, meaning, formula, _ in PLUTO:
        specifications.append((field, nyc, formula, meaning, "As-of verified PLUTO release and field dates",
                               "historical BBL match and harmonized release dictionary",
                               "Check outdated values, definition breaks and redundancy with related fields",
                               vectors[field], len(transactions), "Conditional"))
    for spec in census_specs:
        field = spec["feature"]
        specifications.append((field, spec["source"], spec["calculation"], spec["meaning"],
                               "2021 ACS release usable from New York midnight on 2022-12-09",
                               spec["dependencies"], spec["leakage_risk"],
                               [census[field].get(geoid) for geoid in geographies],
                               census_window, "Reserve" if field == "tract_median_build_year" else "Conditional"))
    specifications.append(("valuation_month", "prediction contract", "month(valuation date)", "Seasonality",
                           "Valuation date is supplied", "None", "One calendar feature before encoding",
                           [day.month for _, _, day in transactions], len(transactions), "Implemented and verified"))
    for field, source, formula, meaning in PROPOSED:
        timing = ("Prior recorded and publicly released as of valuation; permitted fold only" if source == SALES
                  else "Historical geometry or operational status available before valuation")
        specifications.append((field, source, formula, meaning, timing,
                               "Versioned historic source and spatial or temporal join",
                               "Future observations or protected labels; compare related features",
                               [], None, "Verified source; implementation pending" if source == SALES else "Proposed"))
    output.parent.mkdir(parents=True, exist_ok=True)
    seen_vectors = {}
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for field, source, formula, meaning, timing, dependencies, risk, values, window, status in specifications:
            counts = Counter(value for value in values if value is not None)
            usable = sum(counts.values())
            duplicate = ""
            if len(counts) >= 2:
                duplicate = seen_vectors.setdefault(tuple(values), field)
                if duplicate == field:
                    duplicate = ""
            if status == "Conditional" and len(counts) < 2:
                status = "Conditional; insufficient observed variation"
            if duplicate:
                status = "Redundant on measured cohort"
            writer.writerow((field, source, formula, meaning, timing, dependencies, risk, scope,
                             len(transactions), window, usable if window is not None else None,
                             window - usable if window is not None else None,
                             len(counts) if window is not None else None, max(counts.values(), default=0)
                             if window is not None else None, duplicate, status))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scope", default="nine released snapshots, 2019–2022 development")
    args = parser.parse_args()
    run(args.history, args.output, args.manifest, args.scope)
