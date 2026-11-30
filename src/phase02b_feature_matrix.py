"""Generate and audit point-in-time features without training or opening held-out targets."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, time, timezone
from hashlib import file_digest
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
from pyproj import Transformer

from src.nyc_access import restricted_features
from src.phase02b import NYC, PHASE
from src.phase02b_census import feature_specs, historical_census, select_vintage, tract_geoid
from src.phase02b_coverage import CORE_GROUPS_FRESH, core_scoring_sql, load_source_ages
from src.phase02b_feature_roster import PLUTO, PROPOSED, load_parcels, number, property_value, rows
from src.pluto_archive import validate_provenance

NY = ZoneInfo("America/New_York")
PLUTO_SOURCE = "https://www.nyc.gov/assets/planning/download/pdf/data-maps/open-data/pluto_datadictionary.pdf"
NEW_PLUTO = (
    ("garagearea", "Total garage floor area", "garagearea", "nonnegative"),
    ("comarea", "Total commercial floor area", "comarea", "nonnegative"),
    ("special_zoning_district", "Primary special-purpose zoning district", "spdist1", "special"),
    ("floodplain_2007", "Parcel intersects the FEMA 2007 1% annual-chance floodplain", "firm07_flag", "flood"),
)
CATEGORICAL = {field for field, _, _, kind in (*PLUTO, *NEW_PLUTO) if kind in {"category", "special"}}
SQUARE_FEET = {"lotarea", "bldgarea", "garagearea", "comarea"}
FEET = {"lotfront", "lotdepth", "bldgfront", "bldgdepth"}
RATIOS = {"residential_floor_share", "builtfar", "residfar", "commfar", "facilfar"}
DIMENSIONS = ("sale_year", "borough_name", "property_type")
CORE_INPUTS = ("lotarea", "bldgarea", "yearbuilt", "unitsres", "bldgclass", "zonedist1")
COORDINATE_CONVERTER = Transformer.from_crs(2263, 4326, always_xy=True)


def parcel_coordinates(parcel):
    x, y = number(parcel.get("xcoord")), number(parcel.get("ycoord"))
    if x is not None and y is not None and x > 0 and y > 0:
        longitude, latitude = COORDINATE_CONVERTER.transform(x, y)
        if 40.4 <= latitude <= 41 and -74.3 <= longitude <= -73.65:
            return latitude, longitude
    latitude, longitude = number(parcel.get("latitude")), number(parcel.get("longitude"))
    return (latitude, longitude) if (latitude is not None and longitude is not None
        and 40.4 <= latitude <= 41 and -74.3 <= longitude <= -73.65) else (None, None)


def archived_property_value(field, kind, parcel, sale_day):
    if kind == "special":
        return parcel.get("spdist1") or (
            "no_special_district" if "spdist1" in parcel and parcel.get("zonedist1") else None
        )
    if kind == "flood":
        if parcel.get("firm07_flag") == "1":
            return 1
        if parcel.get("firm07_flag") == "0":
            return 0
        return None
    return property_value(field, kind, parcel, sale_day)


def capture_inputs(history, records, restricted_root):
    chronological = sorted((validate_provenance(record)[0].astimezone(timezone.utc), record["release_id"])
                           for record in records)
    times, releases = zip(*chronological)
    with duckdb.connect(config={"memory_limit": "384MB", "threads": 2}) as con:
        hist = con.read_parquet(str(history))
        if "sale_price" in hist.columns or hist.filter(
            "sale_year IS NULL OR sale_year NOT BETWEEN 2019 AND 2022 OR available_at > prediction_timestamp"
        ).limit(1).fetchall():
            raise ValueError("Expected label-free development history with public snapshots")
        hist.create_view("development")
        dev = con.sql("""
            SELECT transaction_id, bbl, sale_date, sale_year, borough_name, property_type, release_id
            FROM development WHERE join_status = 'matched_exact_bbl' ORDER BY transaction_id
        """).fetchall()
        protected = []
        for role in ("calibration", "final"):
            features = restricted_features(con, restricted_root, role)
            for item in features.project(
                "transaction_id, bbl, sale_date, sale_year, borough_name, property_type"
            ).order("transaction_id").fetchall():
                i = bisect_right(times, datetime.combine(item[2], time.min, NY).astimezone(timezone.utc)) - 1
                if i < 0:
                    raise ValueError("Restricted cohort predates the available archive inventory")
                protected.append((*item, releases[i]))
    return dev, protected


def definitions():
    for name, meaning, formula, _ in (*PLUTO, *NEW_PLUTO):
        if name in CATEGORICAL:
            units, kind = "category", "categorical"
        elif name in SQUARE_FEET:
            units, kind = "ft²", "numeric"
        elif name in FEET:
            units, kind = "ft", "numeric"
        elif name in RATIOS:
            units, kind = "ratio", "numeric"
        elif name in {"latitude", "longitude"}:
            units, kind = "WGS84 degrees", "numeric"
            formula = "XCoord/YCoord transformed from EPSG:2263; native WGS84 fallback"
        else:
            units = {"yearbuilt": "year", "alteration_age": "years", "floodplain_2007": "binary",
                     "numfloors": "floors", "unitsres": "units", "numbldgs": "buildings",
                     "easements": "count"}[name]
            kind = "numeric"
        yield (name, "PLUTO", PLUTO_SOURCE, formula, meaning, units, kind,
               "Versioned parcel lookup from BBL or address resolved at valuation date")
    for feature in feature_specs():
        codes = " + ".join(f"{feature.table}_{n:03d}E" for n in feature.numerator)
        if feature.denominator is not None:
            denominator = f"{feature.table}_{feature.denominator:03d}E"
            if feature.denominator_exclusion:
                denominator += f" − {feature.table}_{feature.denominator_exclusion:03d}E"
            codes = f"({codes}) / ({denominator})"
        if feature.units.endswith("km²"):
            codes += " / same-vintage tract land km²"
        yield (feature.name, "ACS", f"https://api.census.gov/data/2021/acs/acs5/groups/{feature.table}.html",
               codes, feature.meaning, feature.units, "numeric",
               "Look up the native historical tract and a Census publication available by valuation")
    yield ("valuation_month", "calendar", "prediction contract", "month(valuation_date)",
           "Seasonality", "month number", "categorical", "Computed from the supplied valuation date")


def build_matrix(transactions, parcels, census):
    for identity, bbl, sale_day, year, borough, prop_type, release in transactions:
        parcel = parcels[release].get(bbl)
        if parcel is None:
            continue
        codes = {2010: tract_geoid(bbl[0], parcel.get("ct2010"), 2010),
                 2020: tract_geoid(bbl[0], parcel.get("bct2020"), 2020)}
        census_year, context = select_vintage(sale_day, codes, census)
        values = {field: archived_property_value(field, kind, parcel, sale_day)
                  for field, _, _, kind in (*PLUTO, *NEW_PLUTO)}
        values["latitude"], values["longitude"] = parcel_coordinates(parcel)
        yield {"transaction_id": identity, "sale_year": year, "borough_name": borough,
               "property_type": prop_type, "release_id": release,
               "sale_date": sale_day, **{f"raw_{name}": parcel.get(name) for name in CORE_INPUTS},
               "acs_vintage": census_year, "valuation_month": sale_day.month, **values, **context}


def annotate_core_cohort(frame, source_vintages):
    """Reuse the replay's mask and keep its inputs outside the feature set."""
    raw_fields = ", ".join(f"raw_{name} AS {name}" for name in CORE_INPUTS)
    with duckdb.connect() as con:
        con.register("features", frame)
        load_source_ages(con, source_vintages)
        con.execute(f"""
            CREATE TEMP VIEW matched AS
            SELECT transaction_id, release_id, sale_date, {", ".join(DIMENSIONS)}, {raw_fields},
                   'matched_exact_bbl' AS join_status
            FROM features
        """)
        flags = con.sql(f"""
            WITH scored AS ({core_scoring_sql(include_transaction_id=True)})
            SELECT transaction_id, core_fields,
                   coalesce(core_fields AND ({CORE_GROUPS_FRESH}), false) AS core_after_mask
            FROM scored
        """).df()
    return frame.drop(columns=[f"raw_{name}" for name in CORE_INPUTS]).merge(
        flags, how="left", on="transaction_id", validate="one_to_one"
    )


def audit_features(dev, specs):
    decisions = {}
    viable = []
    yearly = dev.groupby("sale_year")
    for name, family, *_, value_type, _ in specs:
        series = dev[name].dropna()
        count = len(series)
        distinct = series.nunique()
        most = int(series.value_counts().max()) if count else 0
        coverage = count / len(dev)
        min_year_coverage = float(yearly[name].count().div(yearly.size()).min())
        reason, duplicate = "verified for feasibility", ""
        if name == "tract_median_build_year":
            reason = "reserve: open-ended historical estimates remain incomplete"
        elif distinct < 2 or most / count >= 0.995:
            reason = "constant or near-constant in development"
        elif coverage < 0.8 or min_year_coverage < 0.65:
            reason = "insufficient development coverage"
        else:
            duplicate = next((old for old in viable if dev[name].equals(dev[old])), "")
            if not duplicate and value_type == "numeric":
                for old in viable:
                    if old in CATEGORICAL or old == "valuation_month":
                        continue
                    pair = dev[[name, old]].dropna()
                    if len(pair) >= 0.8 * min(count, dev[old].count()) and len(pair) >= 1000:
                        if (abs(pair[name].corr(pair[old])) >= 0.995
                                and abs(pair[name].rank().corr(pair[old].rank())) >= 0.995):
                            duplicate = old
                            break
            if duplicate:
                reason = "duplicate or near-duplicate in development"
            else:
                viable.append(name)
        decisions[name] = (reason, count, distinct, most, coverage, min_year_coverage, duplicate)
    return decisions, viable


def write_reports(dev, protected, specs, decisions, core_decisions, selected, reports):
    all_rows = pd.concat([dev.drop(columns="transaction_id"), protected], ignore_index=True)
    summary = []
    catalog = []
    distributions = []
    core_coverage = []
    for name, family, source, formula, meaning, units, dtype, acquisition in specs:
        decision, count, distinct, most, coverage, minimum, duplicate = decisions[name]
        core_decision, _, _, _, core_coverage_rate, core_year_minimum, core_duplicate = core_decisions[name]
        status = decision
        if decision == "verified for feasibility" and core_decision != decision:
            status = f"{core_decision} on the freshness-qualified core cohort"
        scope = ("Use the latest compatible released ACS vintage after the next New York midnight"
                 if family == "ACS" else "Use the verified as-of PLUTO snapshot"
                 if family == "PLUTO" else "Use the requested valuation date")
        catalog.append((name, family, source, formula, meaning, units, dtype, acquisition, scope,
                        "Retain null for unavailable or invalid input", "No label or future observation",
                        status, count, distinct, most, coverage, minimum, duplicate,
                        core_coverage_rate, core_year_minimum, core_decision, core_duplicate))
    for name, source, formula, meaning in PROPOSED:
        mode = ("Fold-safe historical training reference after publication" if name.startswith("prior_")
                else "Look up dated geography around the parcel")
        catalog.append((name, "deferred", source, formula, meaning, "", "", mode,
                        "Requires independently dated data before valuation", "Unavailable before implementation",
                        "Validate publication, geometries and safe training scope", "proposed", *([None] * 10)))
    pd.DataFrame(catalog, columns=("feature","source_group","source","original_field_or_formula","meaning",
                                  "units","dtype","inference_method","availability","missing_semantics",
                                  "leakage_rule","status","development_usable","distinct","modal_count",
                                  "coverage","min_year_coverage","duplicate_of","core_coverage",
                                  "core_min_year_coverage","core_status","core_duplicate_of")).to_csv(
        reports / "feature_availability_contract.csv", index=False)
    features = [name for name, *_ in specs]
    for keys, group in all_rows.groupby(list(DIMENSIONS), sort=True):
        for name in features:
            values = group[name].dropna()
            summary.append((*keys, name, len(group), len(values), len(group) - len(values), values.nunique()))
        counts = group[selected].notna().sum(axis=1)
        for usable, records in sorted(Counter(counts).items()):
            distributions.append((*keys, usable, records))
        core_counts = counts[group["core_after_mask"]]
        for usable, records in sorted(Counter(core_counts).items()):
            core_coverage.append((*keys, usable, records))
    pd.DataFrame(summary, columns=(*DIMENSIONS, "feature","rows","usable","missing","distinct")).to_csv(
        reports / "feature_coverage_by_group.csv", index=False)
    pd.DataFrame(distributions, columns=(*DIMENSIONS, "usable_selected_features", "transactions")).to_csv(
        reports / "usable_features_per_property.csv", index=False)
    pd.DataFrame(core_coverage, columns=(*DIMENSIONS, "usable_selected_features", "transactions")).to_csv(
        reports / "core_cohort_feature_coverage.csv", index=False)
    all_rows.groupby(["sale_year","acs_vintage"], dropna=False).size().rename("rows").to_csv(
        reports / "acs_vintage_coverage.csv")
    return {
        "development_matches": len(dev),
        "restricted_feature_matches": {str(year): int(count) for year, count in protected["sale_year"].value_counts().items()},
        "verified_for_feasibility": len(selected),
        "by_source": dict(Counter(family for name, family, *_ in specs if name in selected)),
        "by_status": dict(Counter(row[11] for row in catalog if row[11] != "proposed")),
        "core_by_year": {
            str(year): {name: int(count) for name, count in totals.items()}
            for year, totals in all_rows.groupby("sale_year")[["core_fields", "core_after_mask"]].sum().iterrows()
        },
        "proposed": len(PROPOSED),
        "remaining_to_50": max(0, 50 - len(selected)),
        "selected": selected,
    }


def prepare_cohorts(history):
    manifest = json.loads((PHASE / "validated_local_archives.json").read_text(encoding="utf-8"))
    previous = json.loads((PHASE / "independent_replay_results.json").read_text(encoding="utf-8"))
    with history.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != previous["replay"]["sha256"]:
            raise ValueError("Historical development artifact does not match the verified checkpoint")
    development, protected = capture_inputs(history, manifest, NYC / "restricted")
    wanted = defaultdict(set)
    for _, bbl, *_, release in (*development, *protected):
        wanted[release].add(bbl)
    extra = ("xcoord", "ycoord", "ct2010", "firm07_flag", "spdist1", "garagearea", "comarea")
    parcels = {row["release_id"]: load_parcels(row, wanted[row["release_id"]], extra_fields=extra, require_all=False)
               for row in manifest}
    codes = {2010: set(), 2020: set()}
    for properties in parcels.values():
        for bbl, info in properties.items():
            for geography, key in ((2010, "ct2010"), (2020, "bct2020")):
                if geoid := tract_geoid(bbl[0], info.get(key), geography):
                    codes[geography].add(geoid)
    census = historical_census(codes)
    source_vintages = PHASE / "documented_source_vintages.csv"
    dev = annotate_core_cohort(pd.DataFrame.from_records(build_matrix(development, parcels, census)), source_vintages)
    held_out = annotate_core_cohort(
        pd.DataFrame.from_records(build_matrix(protected, parcels, census)), source_vintages
    )
    return dev, held_out, len(development)


def run(history, out, reports):
    dev, held_out, expected_development = prepare_cohorts(history)
    held_out = held_out.drop(columns="transaction_id")
    expected = {int(row["year"]): int(row["matched"]) for row in rows(PHASE / "replayed_restricted_historical_counts.csv")}
    if len(dev) != expected_development or held_out["sale_year"].value_counts().to_dict() != expected:
        raise ValueError("Feature input cohorts differ from the verified historical match counts")
    specs = list(definitions())
    decisions, selected = audit_features(dev, specs)
    core_decisions, core_selected = audit_features(dev[dev["core_after_mask"]], specs)
    selected = [name for name in selected if name in core_selected]
    expected_core = {
        int(row["sale_year"]): (int(row["core_before_mask"]), int(row["core_after_mask"]))
        for row in rows(PHASE / "replayed_historical_field_specific_core.csv")
    }
    actual_core = pd.concat([dev[["sale_year", "core_fields", "core_after_mask"]],
                             held_out[["sale_year", "core_fields", "core_after_mask"]]])
    if {year: tuple(totals) for year, totals in
        actual_core.groupby("sale_year")[["core_fields", "core_after_mask"]].sum().iterrows()} != expected_core:
        raise ValueError("Feature core cohorts differ from the verified historical count by year")
    out.parent.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    dev.to_parquet(out, index=False)
    summary = write_reports(dev, held_out, specs, decisions, core_decisions, selected, reports)
    with out.open("rb") as stream:
        summary["development_sha256"] = file_digest(stream, "sha256").hexdigest()
    (reports / "feature_matrix_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reports", type=Path, default=PHASE)
    args = parser.parse_args()
    run(args.history, args.output, args.reports)
