"""Produce versioned NYC modelling features and development-only diagnostics."""
import argparse
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import mkdtemp
import re
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd

from src.phase02b import NYC, PHASE, development_sales
from src.phase02b_feature_matrix import definitions, prepare_cohorts

ROLE = {2019: "train", 2020: "train", 2021: "train", 2022: "validation",
        2023: "calibration", 2024: "final"}
FEATURE_ID = "transaction_id"
FORBIDDEN = {"sale_price", "sale_date", "transaction_id", "bbl", "sale_year", "release_id",
             "acs_vintage", "snapshot_age_days", "price_per_sqft", "assesstot", "assessland"}
ZONING = r"[RMC][0-9][A-Z0-9-]*"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def policy_digest(policy):
    return sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def safe_ratio(numerator, denominator):
    return (numerator / denominator.where(denominator.gt(0))).replace([np.inf, -np.inf], np.nan)


def clean(frame, policy):
    """Retain original observations in the caller's frame and audit each correction."""
    if frame[FEATURE_ID].isna().any() or not frame[FEATURE_ID].is_unique:
        raise ValueError("Transaction identity missing or duplicated")
    if not frame.sale_year.isin(ROLE).all():
        raise ValueError("Unexpected sale year")
    frame = frame.copy()
    dates = pd.to_datetime(frame.sale_date, errors="coerce")
    audit = pd.DataFrame(index=frame.index)
    for name, mask in {
        "invalid_sale_date": dates.dt.year.ne(frame.sale_year),
        "outside_scope": ~frame.property_type.isin(policy["scope"]),
        "invalid_lotarea": ~(pd.to_numeric(frame.lotarea, errors="coerce").gt(0)),
        "invalid_bldgarea": ~(pd.to_numeric(frame.bldgarea, errors="coerce").gt(0)),
        "invalid_yearbuilt": ~(pd.to_numeric(frame.yearbuilt, errors="coerce").between(1600, dates.dt.year)
                               & pd.to_numeric(frame.yearbuilt, errors="coerce").mod(1).eq(0)),
        "invalid_unitsres": ~pd.to_numeric(frame.unitsres, errors="coerce").isin(policy["unit_counts"]),
        "invalid_bldgclass": ~frame.bldgclass.astype("string").str.fullmatch(r"[A-Z][0-9]", na=False),
        "invalid_zoning": ~frame.zonedist1.astype("string").str.fullmatch(ZONING, na=False),
        "missing_or_stale_core": ~frame.core_after_mask.fillna(False),
    }.items():
        audit[name] = mask.fillna(True)
    for field in ("lotarea", "bldgarea", "yearbuilt", "unitsres", "bldgclass", "zonedist1"):
        reason = "invalid_zoning" if field == "zonedist1" else f"invalid_{field}"
        frame[field] = frame[field].mask(audit[reason])
    west, south, east, north = policy["nyc_bounds"]
    coords = frame.latitude.between(south, north) & frame.longitude.between(west, east)
    audit["coordinates_masked"] = (~coords & (frame.latitude.notna() | frame.longitude.notna())).fillna(False)
    frame.loc[~coords.fillna(False), ["latitude", "longitude"]] = np.nan
    age = dates.dt.year - frame.yearbuilt
    alteration = pd.to_numeric(frame["alteration_age"], errors="coerce")
    audit["alteration_masked"] = (alteration.notna() & (~alteration.between(0, age))).fillna(False)
    frame["alteration_age"] = alteration.mask(audit.alteration_masked)
    expected_units = frame.property_type.map({"single_family": 1, "two_family": 2, "three_family": 3})
    audit["scope_unit_disagreement_warning"] = (
        expected_units.notna() & frame.unitsres.notna() & expected_units.ne(frame.unitsres)
    ).fillna(False)
    audit["building_class_scope_warning"] = (~frame.bldgclass.astype("string").str.startswith(("A", "B", "C"), na=False)
                                              & frame.bldgclass.notna())
    frame["property_age"] = age
    frame["building_area_per_unit"] = safe_ratio(frame.bldgarea, frame.unitsres)
    frame["land_area_per_unit"] = safe_ratio(frame.lotarea, frame.unitsres)
    frame["building_area_per_floor"] = safe_ratio(frame.bldgarea, frame.numfloors)
    for field in ("lotfront", "lotdepth", "bldgfront", "bldgdepth", "numfloors", "numbldgs"):
        invalid = frame[field].notna() & ~frame[field].gt(0)
        audit[f"{field}_masked"] = invalid
        frame[field] = frame[field].mask(invalid)
    exclude_columns = [name for name in audit if name.startswith("invalid_") or name in {"outside_scope","missing_or_stale_core"}]
    reason = pd.Series(pd.NA, index=frame.index, dtype="string")
    for column in exclude_columns:
        reason = reason.mask(reason.isna() & audit[column], column)
    return frame, audit.assign(primary_reason=reason)


ENGINEERED = {
    "property_age": ("year(sale_date) - yearbuilt", "years", "Age at valuation"),
    "building_area_per_unit": ("bldgarea / unitsres", "ft² per unit", "Gross space per dwelling"),
    "land_area_per_unit": ("lotarea / unitsres", "ft² per unit", "Parcel space per dwelling"),
    "building_area_per_floor": ("bldgarea / numfloors", "ft² per floor", "Mean floor plate"),
}


def nearly_identical(first, second):
    if not pd.api.types.is_numeric_dtype(second):
        return False
    pairs = pd.concat([first, second], axis=1).dropna()
    if len(pairs) < max(1000, .8 * min(first.count(), second.count())):
        return False
    left, right = pairs.iloc[:, 0], pairs.iloc[:, 1]
    return abs(left.corr(right)) >= .995 and abs(left.rank().corr(right.rank())) >= .995


def select_features(dev, candidates, policy):
    if dev.empty or not dev.sale_year.isin((2019, 2020, 2021, 2022)).all():
        raise ValueError("Feature selection requires development records only")
    selected, reasons, comparable = [], {}, {}
    for name in candidates:
        if name in FORBIDDEN or re.search(r"price|target|^raw_|^audit_", name, re.I):
            raise ValueError(f"Forbidden modelling feature: {name}")
        value = dev[name]
        normalized = (value.astype("float64") if pd.api.types.is_numeric_dtype(value)
                      else value.astype("string"))
        available = value.notna().groupby(dev.sale_year).mean().min()
        frequency = value.value_counts(normalize=True)
        if available < policy["minimum_feature_coverage_per_development_year"]:
            reasons[name] = "insufficient development coverage"
        elif frequency.empty or frequency.iloc[0] >= policy["near_constant_max_share"]:
            reasons[name] = "constant or near-constant"
        elif any(normalized.equals(other) for other in comparable.values()):
            reasons[name] = "exact duplicate"
        elif name in ENGINEERED and any(
            nearly_identical(value, dev[other]) for other in selected
        ):
            reasons[name] = "near-duplicate of existing modelling information"
        else:
            selected.append(name)
            comparable[name] = normalized
            reasons[name] = "eligible"
    return selected, reasons


def check_gates(records, fields, policy):
    return {"records_pass": records >= policy["minimum_records"],
            "features_pass": fields >= policy["minimum_features"]}


def development_labels():
    with duckdb.connect(config={"memory_limit": "256MB", "threads": 2}) as con:
        development_sales(con, NYC / "sales")
        return con.sql("""
            SELECT transaction_id, sale_price, bbl, sale_date, sale_year, borough_name,
                   property_type, exclusion_reason
            FROM development ORDER BY transaction_id
        """).df()


def assert_frozen(path, expected):
    package = json.loads(path.read_text(encoding="utf-8"))
    reported = package.pop("sha256")
    if expected != reported or policy_digest(package) != expected:
        raise ValueError("Frozen policy has changed")
    return package


def sequential_waterfall(counts, foundation, path):
    """Extend the Phase 02B verified candidate and exact-match reconciliation."""
    result = []
    for year, role in ROLE.items():
        previous = foundation.loc[foundation.year.eq(year)].copy()
        if previous.empty:
            raise ValueError(f"Missing reconciliation foundation for {year}")
        prior = None
        for row in previous.itertuples():
            if row.previous - row.excluded != row.surviving or (prior is not None and prior != row.previous):
                raise ValueError(f"Broken upstream waterfall for {year}")
            result.append((year, role, row.stage, row.previous, row.excluded, row.surviving))
            prior = row.surviving
            if row.stage == "historical_match":
                break
        if result[-1][2] != "historical_match":
            raise ValueError(f"No historical match stage for {year}")
        selected_counts = {r["reason"]: r["count"] for r in counts if r["year"] == year}
        if prior != sum(selected_counts.values()):
            raise ValueError(f"Cleaned candidate count disagrees with historical matches for {year}")
        retained = selected_counts.pop("retained", 0)
        for reason, excluded in sorted(selected_counts.items()):
            result.append((year,role,reason,prior,excluded,prior-excluded))
            prior -= excluded
        if retained != prior:
            raise ValueError(f"Persisted rows disagree with the waterfall for {year}")
    pd.DataFrame(result, columns=["year","role","stage","previous","excluded","surviving"]).to_csv(path,index=False)


def policies_and_counts(path, frame, indexed, audits, selected):
    counts = []
    artifacts = []
    for year, role in ROLE.items():
        part = frame[frame.sale_year.eq(year)]
        flags = audits.loc[part.index]
        keep = part.loc[flags.primary_reason.isna()]
        sub = path / role
        sub.mkdir(exist_ok=True)
        share = sub / f"{year}_features.parquet"
        keep[[FEATURE_ID, *selected]].sort_values(FEATURE_ID).to_parquet(share, index=False)
        persisted = pd.read_parquet(share, columns=[FEATURE_ID])
        if len(persisted) != len(keep) or not persisted[FEATURE_ID].is_unique:
            raise ValueError("Persisted feature count or identity mismatch")
        artifacts.append({"role": role, "kind": "features", "year": year,
                          "rows": len(persisted), "path": share.relative_to(path).as_posix(),
                          "sha256": digest(share)})
        if year <= 2022:
            target = sub / f"{year}_targets.parquet"
            target_rows = indexed.reindex(persisted[FEATURE_ID])["sale_price"]
            if target_rows.isna().any():
                raise ValueError("Unmatched development target")
            target_rows.rename_axis(FEATURE_ID).reset_index().to_parquet(target, index=False)
            artifacts.append({"role": role, "kind": "development targets", "year": year,
                              "rows": len(target_rows), "path": target.relative_to(path).as_posix(),
                              "sha256": digest(target)})
        for item, count in flags.primary_reason.fillna("retained").value_counts().items():
            counts.append({"year": year, "role": role, "reason": item, "count": int(count)})
    pd.DataFrame(counts).sort_values(["year","reason"]).to_csv(path / "cleaning_reconciliation.csv", index=False)
    pd.DataFrame(artifacts).to_csv(path / "partition_manifest.csv", index=False)
    foundation = pd.read_csv(PHASE / "full_period_historical_reconciliation.csv")
    sequential_waterfall(counts, foundation, path / "sequential_waterfall.csv")
    return sum(item["rows"] for item in artifacts if item["kind"] == "features")


def run(history, output, config):
    from src.phase03_eda import generate

    started = perf_counter()
    if output.exists():
        raise FileExistsError("Choose a new versioned output directory")
    policy = json.loads(config.read_text(encoding="utf-8-sig"))
    if policy["minimum_price_usd"] != 10000:
        raise ValueError("Cleaned roles must use the upstream frozen $10,000 screen")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=output.name + ".partial.", dir=output.parent))
    dev, protected, expected = prepare_cohorts(history)
    if len(dev) != expected:
        raise ValueError("Historic matches do not reconcile")
    selected_before = pd.read_csv(PHASE / "feature_availability_contract.csv")
    selected_before = selected_before.loc[
        selected_before.status.eq("verified for feasibility") &
        selected_before.core_status.eq("verified for feasibility"), "feature"].tolist()
    labels = development_labels()
    if not labels.transaction_id.is_unique:
        raise ValueError("Development IDs are ambiguous")
    indexed = labels.set_index(FEATURE_ID)
    dev, dev_audit = clean(dev, policy)
    retained = dev.loc[dev_audit.primary_reason.isna()]
    if indexed.reindex(retained[FEATURE_ID]).sale_price.lt(policy["minimum_price_usd"]).any():
        raise ValueError("Frozen price screen disagrees with development ingestion")
    selected, reasons = select_features(retained, [*selected_before, *ENGINEERED], policy)
    frozen = {"rules": policy, "selected_features": selected, "history_sha256": digest(history),
              "feature_availability_sha256": digest(PHASE / "feature_availability_contract.csv"),
              "source_manifest_sha256": digest(PHASE / "validated_local_archives.json"),
              "census_manifest_sha256": digest(PHASE / "census_historical_sources.csv")}
    sha = policy_digest(frozen)
    (stage / "frozen_policy.json").write_text(json.dumps({**frozen, "sha256": sha}, indent=2), encoding="utf-8")
    frozen = assert_frozen(stage / "frozen_policy.json", sha)
    protected, protected_audit = clean(protected, frozen["rules"])
    frame = pd.concat([dev, protected], ignore_index=True)
    audits = pd.concat([dev_audit, protected_audit], ignore_index=True)
    if not frame[FEATURE_ID].is_unique:
        raise ValueError("Cohorts overlap")
    count = policies_and_counts(stage, frame, indexed, audits, selected)
    pd.concat([dev[["transaction_id", "sale_year", "sale_date", "release_id", "acs_vintage", "borough_name", "property_type"]],
               dev_audit], axis=1).to_parquet(stage / "development_cleaning_audit.parquet", index=False)
    with (stage / "restricted_access.json").open("w", encoding="utf-8") as stream:
        json.dump({"input": "restricted feature stores", "roles": ["calibration", "final"],
                   "operation": "frozen cleaning and compliance counts", "target_access": False,
                   "upstream_manifest_sha256": digest(PHASE / "restricted_cohort_manifest.csv"),
                   "policy_sha256": sha}, stream, indent=2)
    spec = {name: (group, source, formula, meaning, units, kind, method)
            for name, group, source, formula, meaning, units, kind, method in definitions()}
    schema = []
    for name, reason in reasons.items():
        if name in ENGINEERED:
            formula, units, meaning = ENGINEERED[name]
            group, source, kind, method = "engineered", "PLUTO and valuation calendar", "numeric", "Point-in-time PLUTO and valuation date"
        else:
            group, source, formula, meaning, units, kind, method = spec[name]
        schema.append(dict(feature=name, source_group=group, source=source, formula=formula, meaning=meaning,
                           units=units, type=kind, availability=method, verdict=reason,
                           missing_semantics="null for unavailable, invalid, or undefined ratio",
                           permissible_range={
                               "lotarea": "positive", "bldgarea":"positive", "unitsres": "1, 2, or 3",
                               "yearbuilt": "integer from 1600 through valuation year",
                               "bldgclass": "one letter and digit; scope conflicts flagged",
                               "zonedist1": "NYC residential, manufacturing or commercial code syntax",
                               "latitude": "40.4–41.0 degrees", "longitude": "-74.3 to -73.65 degrees",
                               "valuation_month": "1–12", "property_age": "nonnegative"
                           }.get(name, "source-domain value with upstream validation"),
                           fit_scope="none; roster verified on development only",
                           leakage_verdict="no target dependency or future publication",
                           role="model_feature" if reason=="eligible" else "excluded_candidate"))
    schema.extend([
        dict(feature="transaction_id", type="string", role="identifier", verdict="forbidden as predictor"),
        dict(feature="sale_price", type="float64", units="USD", role="target", verdict="forbidden as predictor"),
        dict(feature="sale_year", type="integer", role="audit", verdict="excluded"),
        dict(feature="release_id", type="string", role="audit", verdict="excluded"),
        dict(feature="acs_vintage", type="integer", role="audit", verdict="excluded"),
    ])
    pd.DataFrame(schema).to_csv(stage / "canonical_schema.csv", index=False)
    eda_start = perf_counter()
    historical_audit = pd.read_parquet(history, columns=["transaction_id","snapshot_age_days",
                                                       "available_at","prediction_timestamp"])
    dev = dev.merge(historical_audit, on="transaction_id", how="left", validate="one_to_one")
    if dev.available_at.isna().any() or dev.available_at.gt(dev.prediction_timestamp).any():
        raise ValueError("Phase 03 historic audit failed point-in-time validation")
    generate(dev, dev_audit, labels, selected, stage)
    dev_meta = ["transaction_id", "sale_year", "sale_date", "release_id", "acs_vintage",
                "borough_name", "property_type", "snapshot_age_days", "available_at", "prediction_timestamp"]
    dev[dev_meta].to_parquet(stage / "development_provenance.parquet", index=False)
    summary = {"records": count, "meaningful_features": len(selected), **check_gates(count, len(selected), policy),
               "policy_sha256": sha, "clean_and_engineer_seconds": eda_start-started,
               "eda_seconds": perf_counter()-eda_start, "holdout_targets_read": False}
    (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if output.exists():
        raise FileExistsError("Versioned output appeared during execution")
    stage.rename(output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/phase03_cleaning.json"))
    args = parser.parse_args()
    run(args.history, args.output, args.config)
