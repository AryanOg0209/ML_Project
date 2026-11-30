"""Point-in-time ACS tract estimates for the Phase 02B feasibility audit."""
import csv
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import file_digest
import io
from pathlib import Path
import re
from typing import NamedTuple
from zipfile import ZipFile

from src.phase02b import PHASE
from src.phase02b_feature_roster import COUNTY, number, rows

ACS_ROOT = Path("data/raw/nyc/context/acs/historical")
PUBLICATION = {
    2017: date(2018, 12, 6),
    2018: date(2019, 12, 19),
    2019: date(2020, 12, 10),
    2020: date(2022, 3, 17),
    2021: date(2022, 12, 8),
}


class CensusFeature(NamedTuple):
    name: str
    table: str
    numerator: tuple[int, ...]
    denominator: int | None
    units: str
    meaning: str
    denominator_exclusion: int | None = None


EXTRA = (
    CensusFeature("tract_vacant_for_rent_share", "B25004", (2,), 1, "share", "Vacant units advertised for rent among vacancies"),
    CensusFeature("tract_median_rooms", "B25018", (1,), None, "rooms", "Median rooms per dwelling"),
    CensusFeature("tract_median_move_year", "B25039", (1,), None, "year", "Median year the householder moved in"),
    CensusFeature("tract_oil_heat_share", "B25040", (5,), 1, "share", "Occupied units using fuel oil or kerosene"),
    CensusFeature("tract_three_plus_vehicle_share", "B08201", (5, 6), 1, "share", "Households with at least three vehicles"),
    CensusFeature("tract_work_from_home_share", "B08301", (21,), 1, "share", "Workers working at home"),
    CensusFeature("tract_walk_commute_share", "B08301", (19,), 1, "share", "Workers walking to work"),
    CensusFeature("tract_incomplete_plumbing_share", "B25047", (3,), 1, "share", "Housing units lacking complete plumbing"),
    CensusFeature("tract_incomplete_kitchen_share", "B25051", (3,), 1, "share", "Housing units lacking complete kitchen facilities"),
    CensusFeature("tract_owner_mortgage_share", "B25081", (2,), 1, "share", "Owner-occupied stock subject to mortgage or similar debt"),
    CensusFeature("tract_median_owner_cost", "B25088", (1,), None, "USD/month", "Median selected monthly homeowner costs in release dollars"),
    CensusFeature("tract_rent_burden_share", "B25070", (7, 8, 9, 10), 1, "share", "Renters with gross rent at least 30% of computed income", 11),
    CensusFeature("tract_pre_1940_share", "B25034", (11,), 1, "share", "Housing stock built in 1939 or earlier"),
    CensusFeature("tract_attached_house_share", "B25024", (3,), 1, "share", "Housing units in one-unit attached buildings"),
    CensusFeature("tract_population_density", "B01003", (1,), None, "people/km²", "Resident population per square kilometre of land"),
)


def feature_specs():
    old = []
    for row in rows(PHASE / "acs2021_feasibility_profile.csv"):
        fields = re.findall(r"(B\d{5})_(\d{3})E", row["calculation"])
        table = fields[0][0]
        codes = tuple(int(code) for _, code in fields)
        denominator = codes[-1] if row["units"] == "share" else None
        old.append(CensusFeature(row["feature"], table, codes[:-1] if denominator else codes,
                                 denominator, row["units"], row["meaning"]))
    return (*old, *EXTRA)


def tract_geoid(borough, tract, geography):
    if borough not in COUNTY or not tract:
        return None
    if geography == 2020:
        if not re.fullmatch(rf"{borough}[0-9]{{6}}", tract):
            return None
        code = tract[1:]
    elif geography == 2010:
        if not re.fullmatch(r"[0-9]{1,4}(\.[0-9]{1,2})?", tract):
            return None
        try:
            code = f"{int(Decimal(tract) * 100):06d}"
        except InvalidOperation:
            return None
    else:
        raise ValueError(f"Unknown tract geography: {geography}")
    return "36" + COUNTY[borough] + code if code != "000000" else None


def select_vintage(sale_date, geoids, vintages):
    """Latest released vintage compatible with this historical parcel's native tract."""
    for year in sorted(vintages, reverse=True):
        if sale_date < PUBLICATION[year] + timedelta(days=1):
            continue
        geoid = geoids[2020 if year >= 2020 else 2010]
        if geoid and geoid in vintages[year]:
            return year, vintages[year][geoid]
    return None, {}


def calculate(feature, estimates, land_area):
    values = [number(estimates.get(code)) for code in feature.numerator]
    if any(value is None or value < 0 for value in values):
        return None
    total = sum(values)
    if feature.denominator is not None:
        denominator = number(estimates.get(feature.denominator))
        if feature.denominator_exclusion:
            exclusion = number(estimates.get(feature.denominator_exclusion))
            if denominator is None or exclusion is None or exclusion < 0:
                return None
            denominator -= exclusion
        return total / denominator if denominator and 0 <= total <= denominator else None
    if feature.name in {"tract_population_density", "tract_housing_density"}:
        return total / land_area if land_area and land_area > 0 else None
    return total if total > 0 else None


def verified_path(path, manifest):
    record = manifest.get(path.as_posix())
    if record is None:
        raise ValueError(f"Unmanifested ACS source: {path}")
    with path.open("rb") as stream:
        if path.stat().st_size != int(record["bytes"]) or file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"ACS source changed: {path}")
    return path


def required_columns(features):
    result = {}
    for feature in features:
        codes = result.setdefault(feature.table, set())
        codes.update(feature.numerator)
        codes.update(code for code in (feature.denominator, feature.denominator_exclusion) if code is not None)
    return result


def year_sequences(year, required, wanted, manifest):
    folder = ACS_ROOT / str(year)
    lookup = verified_path(folder / "lookup.txt", manifest)
    sequences = {}
    labels = {}
    with lookup.open(encoding="latin-1", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) < 8 or row[1] not in required or not row[2].isdigit():
                continue
            _, table, seq, code, start, cells, *_ = row
            if start.strip().isdigit():
                width = int(cells.split()[0])
                required_codes = required[table]
                if max(required_codes) > width:
                    raise ValueError(f"Unrecognized field layout: {year} {table}")
                sequences.setdefault(int(seq), {})[table] = {
                    code: int(start) + code - 2 for code in required_codes
                }
            elif code.strip().isdigit():
                labels[table, int(code)] = row[7]
    if {table for tables in sequences.values() for table in tables} != required.keys():
        raise ValueError(f"Incomplete ACS table lookup for {year}")
    if labels["B25034", 11].strip().lower() != "built 1939 or earlier":
        raise ValueError(f"Pre-1940 ACS category changed in {year}")
    with ZipFile(verified_path(folder / "geographies.zip", manifest)) as archive:
        member = next(name for name in archive.namelist() if Path(name).name.lower() == f"g{year}5ny.csv")
        with archive.open(member) as source:
            geo = {}
            for row in csv.reader(io.TextIOWrapper(source, encoding="latin-1")):
                if len(row) > 5 and row[2] == "140":
                    geoid = next((cell.split("US")[-1] for cell in row if re.fullmatch(r"1400+US36[0-9]{9}", cell)), None)
                    if geoid in wanted:
                        geo[row[4]] = geoid
    results = {geoid: {} for geoid in geo.values()}
    for seq, tables in sequences.items():
        filename = f"{year}5ny{seq:04d}000"
        with ZipFile(verified_path(folder / f"{filename}.zip", manifest)) as archive:
            member = next(name for name in archive.namelist() if Path(name).name.lower() == f"e{filename}.txt")
            with archive.open(member) as source:
                seen = set()
                for row in csv.reader(io.TextIOWrapper(source, encoding="latin-1")):
                    geoid = geo.get(row[5])
                    if geoid:
                        if geoid in seen:
                            raise ValueError(f"Duplicate tract estimates for {year} sequence {seq}")
                        seen.add(geoid)
                        for table, columns in tables.items():
                            results[geoid][table] = {code: row[index] for code, index in columns.items()}
    return results


def latest_tables(required, wanted, manifest):
    previous = {row["table"]: row for row in rows(PHASE / "acs2021_source_manifest.csv")}
    results = {}
    for table, codes in required.items():
        source = previous.get(table)
        path = Path(source["local_source"]) if source else ACS_ROOT / "2021" / f"acsdt5y2021-{table.lower()}.dat"
        for row in rows(verified_path(path, manifest), "|"):
            geoid = row["GEO_ID"][9:]
            if row["GEO_ID"].startswith("1400000US") and geoid in wanted:
                results.setdefault(geoid, {})[table] = {code: row[f"{table}_E{code:03d}"] for code in codes}
    return results


def historical_census(geoids):
    specifications = feature_specs()
    manifest = {row["path"]: row for row in rows(PHASE / "census_historical_sources.csv")}
    manifest.update({row["local_source"]: row for row in rows(PHASE / "acs2021_source_manifest.csv")})
    required = required_columns(specifications)
    result = {}
    for year in PUBLICATION:
        wanted = geoids[2020 if year >= 2020 else 2010]
        if year == 2021:
            tables = latest_tables(required, wanted, manifest)
            geography = ACS_ROOT.parent / "2021/2021_gaz_tracts_36.txt"
        else:
            tables = year_sequences(year, required, wanted, manifest)
            geography = ACS_ROOT / str(year) / "gazetteer.txt"
        land = {row["GEOID"]: float(row["ALAND"]) / 1e6
                for row in rows(verified_path(geography, manifest), "\t") if row["GEOID"] in wanted}
        result[year] = {geoid: {feature.name: calculate(feature, values.get(feature.table, {}), land.get(geoid))
                                for feature in specifications} for geoid, values in tables.items()
                        if values}
        if not result[year]:
            raise ValueError(f"No verified tract matches for ACS {year}; check geography codes")
    return result
