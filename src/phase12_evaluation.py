"""Freeze a one-time final cohort, then authorize an exact target join."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from threadpoolctl import threadpool_limits

from src.phase02b import NYC, PHASE
from src.phase03_clean import digest, policy_digest
from src.phase04_verify import verify as verify_splits
from src.phase05_study import ROOT, SPLITS, normalized
from src.phase06_baseline import CONFIG as BASELINE_CONFIG, CORE, matrix
from src.phase06_history import historical_predictions, location
from src.phase07_benchmark import load_data
from src.phase11_intervals import bounds
from src.phase11_serving import Request, ServingBundle, predict_price
from src.phase11_training import MODELS, canonical_digest, read, strict_manifest, write

PUBLIC = Path("reports/phase12")
PRIVATE = NYC / "phase12"
CONFIG = Path("configs/phase12_evaluation.json")
PROTOCOL = PUBLIC / "protocol_lock.json"
RECEIPT = PUBLIC / "prediction_lock.json"
ACCESS = PUBLIC / "target_access.json"
PREDICTIONS = Path("reports/final_predictions.parquet")
JOINED = PRIVATE / "evaluated_rows.parquet"
STATE = Path("docs/PROJECT_STATE.json")


def now():
    return datetime.now(timezone.utc).isoformat()


def exclusive_json(path, body):
    with path.open("x", encoding="utf8") as stream:
        json.dump(body, stream, indent=2, allow_nan=False)
        stream.write("\n")


def status(value):
    state = read(STATE)
    state["final_test_status"] = value
    write(STATE, state)


def final_features(protocol):
    rules = protocol["rules"]
    path = ROOT / "final/2024_features.parquet"
    if digest(path) != protocol["final_features_sha256"]:
        raise ValueError("Final feature file changed")
    # Checksum of the manifest is validated before querying its date and group metadata.
    manifest = SPLITS / "manifest.parquet"
    if digest(manifest) != protocol["split_hashes"]["manifest.parquet"]:
        raise ValueError("Final membership changed")
    roles = pd.read_parquet(manifest, columns=["transaction_id", "property_hash", "sale_date",
                                            "sale_year", "borough_name", "property_type", "role", "purge_reason"])
    final = roles.loc[roles.role.eq("final") & roles.purge_reason.eq("")].sort_values("transaction_id")
    forbidden = roles.loc[roles.role.ne("final") & roles.purge_reason.eq(""), "property_hash"]
    if (len(final) != rules["rows"] or not final.transaction_id.is_unique or not final.sale_year.eq(rules["year"]).all()
            or not final.sale_date.dt.year.eq(rules["year"]).all() or final.property_hash.isin(forbidden).any()):
        raise ValueError("Final cohort violated frozen membership, chronology or property isolation")
    meta = final.set_index("transaction_id")[["property_hash", "sale_date", "borough_name", "property_type"]]
    raw = pd.read_parquet(path).set_index("transaction_id")
    if not raw.index.is_unique or set(raw.index) != set(meta.index) or list(raw) != protocol["raw_feature_schema"]:
        raise ValueError("Final feature schema or IDs differ from the locked artifacts")
    return raw.loc[meta.index], meta


def preflight():
    if PROTOCOL.exists() or ACCESS.exists():
        raise FileExistsError("Existing Phase 12 protocol or target access")
    rules = read(CONFIG)
    approved = subprocess.check_output(["git", "rev-parse", f"{rules['approved_checkpoint']}^{{commit}}"],
                                       text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", approved, "HEAD"], check=True)
    phase11 = read(Path("reports/phase11/verification.json"))
    state = read(STATE)
    tests = (PUBLIC / "prerequisite_tests.txt").read_text(encoding="utf-8-sig").strip()
    gate = (PUBLIC / "preopen_gate_tests.txt").read_text(encoding="utf-8-sig").strip()
    if ("218 passed" not in tests or "failed" in tests or "skipped" in tests
            or "4 passed" not in gate or "failed" in gate or "skipped" in gate
            or not phase11["phase11_fully_verified"] or phase11["final_targets_opened"]
            or state["final_test_status"] != "RESERVED_OPERATIONAL_ACCESS_RECORDED"
            or state["phases"]["12"]["status"] != "NOT_STARTED"):
        raise PermissionError("Prerequisite tests or final-test seal did not pass")
    for name, value in phase11["aggregate_artifact_canonical_sha256"].items():
        if canonical_digest(name) != value:
            raise ValueError(f"Phase 11 evidence changed: {name}")
    bundle = ServingBundle()
    proof = verify_splits(SPLITS)
    anchor = read(Path("reports/phase04/verification.json"))
    if proof != anchor or proof["sha256"]["manifest.parquet"] != bundle.lock["data_manifest_sha256"]:
        raise ValueError("Approved data split changed")
    training = strict_manifest(("train", "validation"))
    if policy_digest(training.index.tolist()) != bundle.lock["training_id_hash"]:
        raise ValueError("Development training IDs changed")
    clean = read(Path("reports/phase03/verification.json"))
    for name, value in clean["sha256"].items():
        if digest(ROOT / name) != value:
            raise ValueError(f"Cleaned file changed: {name}")
    if not clean["records_pass"] or not clean["features_pass"]:
        raise ValueError("Dataset compliance gate failed")
    schema = "reports/phase03/canonical_schema.csv"
    if canonical_digest(schema) != bundle.lock["canonical_schema_sha256"]:
        raise ValueError("Canonical feature schema changed")
    source_paths = (
        CONFIG, BASELINE_CONFIG, "src/phase12_evaluation.py", "src/phase12_reporting.py", "src/phase12_verify.py",
        "tests/test_phase12.py", "reports/phase12/preflight_serialization_retry.json",
        "src/phase06_baseline.py", "src/phase06_history.py", "src/phase06_uncertainty.py",
        "src/metrics.py", "src/phase11_serving.py", "reports/phase11/support_binding.json",
        "reports/phase11/calibration_binding.json", "reports/phase11/final_candidate_registry.json",
        "reports/phase11/verification.json", "reports/phase11/candidate_comparison.csv",
        "reports/cv_benchmark.csv", "reports/baseline_benchmark.csv", "reports/efficiency.csv",
        "reports/phase02b/restricted_cohort_manifest.csv", schema,
    )
    protocol = {
        "frozen_at_utc": now(), "rules": rules, "verified_checkpoint": approved,
        "predictor_lock_sha256": bundle.lock["lock_sha256"],
        "interval_parameters_sha256": canonical_digest(MODELS / "interval_parameters.json"),
        "artifact_hashes": bundle.lock["artifacts"],
        "source_hashes": {Path(p).as_posix(): canonical_digest(p) for p in source_paths},
        "dataset_sha256": proof["dataset_sha256"], "split_hashes": proof["sha256"],
        "final_features_sha256": clean["sha256"]["final/2024_features.parquet"],
        "raw_feature_schema": bundle.lock["raw_feature_schema"],
        "prerequisite_tests_sha256": canonical_digest(PUBLIC / "prerequisite_tests.txt"),
        "preopen_gate_tests_sha256": canonical_digest(PUBLIC / "preopen_gate_tests.txt"),
    }
    raw, meta = final_features(protocol)
    protocol["final_ids_sha256"] = policy_digest(meta.index.tolist())
    protocol["final_date_range"] = [str(meta.sale_date.min().date()), str(meta.sale_date.max().date())]
    protocol["training_rows"] = len(training)
    protocol["training_date_range"] = [str(training.sale_date.min().date()), str(training.sale_date.max().date())]
    protocol["calibration_rows"] = proof["primary_role_counts"]["calibration"]
    protocol["dataset_rows"] = clean["records"]
    protocol["dataset_features"] = clean["features"]
    exclusive_json(PROTOCOL, {**protocol, "protocol_sha256": policy_digest(protocol)})
    print("Protocol frozen. Final features", len(raw), "targets sealed", flush=True)


def verify_protocol():
    doc = read(PROTOCOL)
    anchor = doc.pop("protocol_sha256")
    if policy_digest(doc) != anchor:
        raise ValueError("Frozen protocol was modified")
    for path, expected in doc["source_hashes"].items():
        if canonical_digest(path) != expected:
            raise ValueError(f"Frozen Phase 12 input changed: {path}")
    bundle = ServingBundle()
    if (bundle.lock["lock_sha256"] != doc["predictor_lock_sha256"]
            or canonical_digest(MODELS / "interval_parameters.json") != doc["interval_parameters_sha256"]
            or canonical_digest(PUBLIC / "prerequisite_tests.txt") != doc["prerequisite_tests_sha256"]
            or canonical_digest(PUBLIC / "preopen_gate_tests.txt") != doc["preopen_gate_tests_sha256"]):
        raise ValueError("Frozen model, calibration or prerequisite test proof changed")
    return {**doc, "protocol_sha256": anchor}, bundle


def baseline_predictions(raw, meta, bundle):
    X, y, _, cats, _ = load_data()
    train = strict_manifest(("train", "validation")).index
    if policy_digest(train.tolist()) != bundle.lock["training_id_hash"]:
        raise ValueError("Baseline reference training IDs changed")
    # These two deterministic Phase 06 recipes have no persisted coefficients.
    # Reconstruct on the frozen development cohort using their published designs.
    combined = pd.concat([X.loc[train], raw], verify_integrity=True)
    combined = normalized(combined, cats)
    cfg = read(BASELINE_CONFIG)
    yr = y.loc[train]
    ref = bundle.comparables.reference
    if not ref.index.isin(train).all() or not np.isfinite(ref.price.to_numpy()).all():
        raise ValueError("Historical reference escaped the development pool")
    history = historical_predictions(ref, location(raw, meta), 500000.)
    return {
        "global_mean": float(yr.mean()), "global_median": float(yr.median()),
        "local_median": history.neighborhood, "comparables": history.comparables,
        "core_ols": matrix(combined, y, cats, train, raw.index, CORE, LinearRegression(), "raw", cfg),
        "full_ridge": matrix(combined, y, cats, train, raw.index, combined.columns,
                             Ridge(alpha=10, solver="lsqr"), cfg["training_target"], cfg),
    }, history


def check_serving_parity(bundle, raw, predictions, rules):
    sample = predictions.iloc[np.linspace(0, len(predictions)-1, 5, dtype=int)]
    for identity, row in sample.iterrows():
        for mode, model in rules["interval_modes"].items():
            allowed = list(raw) if mode == "full" else bundle.rules["limited_fields"]
            values = raw.loc[identity, allowed]
            request = Request(row.sale_date.date(), row.borough_name, row.property_type,
                              {k: None if pd.isna(v) else v for k, v in values.to_dict().items()},
                              mode=mode, source_available_on=row.sale_date.date())
            served = predict_price(bundle, request)
            np.testing.assert_allclose([served.estimate_usd, *served.interval_usd],
                                       [row[model], row[f"{mode}_lower"], row[f"{mode}_upper"]],
                                       rtol=1e-9, atol=1e-4)
    return len(sample)


def predict_final():
    if RECEIPT.exists() or PREDICTIONS.exists() or ACCESS.exists():
        raise FileExistsError("Final predictions or target access already exists")
    protocol, bundle = verify_protocol()
    raw, meta = final_features(protocol)
    if policy_digest(meta.index.tolist()) != protocol["final_ids_sha256"]:
        raise ValueError("Final ID digest changed")
    model_names = protocol["rules"]["models"]
    output, dimensions = {}, {}
    names = bundle.lock["base_model_recipes"]
    for name in names:
        candidate = joblib.load(MODELS / f"full_{name}.joblib")
        output[name] = candidate.predict(raw)
        encoded = candidate.preprocessor.transform(normalized(raw.iloc[:1], list(candidate.categories))).shape[1]
        dimensions[name] = {"raw": len(candidate.features), "encoded": encoded, "estimator": candidate.components or encoded}
    for name, recipe in bundle.policy["stack_comparators"].items():
        values = np.column_stack([output[key.removeprefix("full_")] for key in recipe["models"]])
        output[f"stack_{name}"] = np.expm1(np.clip(np.log1p(np.maximum(values, 1.0)) @ recipe["weights"]
                                                  + recipe["intercept"], np.log1p(1.),
                                                  np.log1p(bundle.policy["max_training_price"])))
    prediction = meta.copy()
    declared_units = raw.unitsres
    inferred_units = meta.property_type.map({"single_family": 1, "two_family": 2, "three_family": 3})
    prediction["unit_count_and_property_type_disagree"] = declared_units.notna() & declared_units.ne(inferred_units)
    for mode, name in protocol["rules"]["interval_modes"].items():
        points, flags, selected = bundle.score(raw, meta, mode)
        output[name] = points.point
        lower, upper = bounds(points, bundle.intervals[mode], bundle.lock["interval_methods"][mode], bundle.rules)
        if not np.isfinite(upper).all() or not ((lower <= points.point) & (points.point <= upper)).all():
            raise ValueError("Invalid frozen prediction interval")
        prediction[f"{mode}_lower"] = lower
        prediction[f"{mode}_upper"] = upper
        prediction[f"{mode}_spread"] = points.spread
        prediction[f"{mode}_warnings"] = [
            json.dumps([col.removeprefix("flag_") for col, has in zip(flags.filter(regex="^flag_").columns, row) if has])
            for row in flags.filter(regex="^flag_").to_numpy()
        ]
        prediction[f"{mode}_missing"] = selected.isna().sum(axis=1)
        model = bundle.limited if mode == "limited" else next(iter(bundle.models.values()))
        encoded = model.preprocessor.transform(normalized(selected.iloc[:1], list(model.categories))).shape[1]
        dimensions[name] = {"raw": len(selected.columns), "encoded": encoded, "estimator": encoded}
    base, history = baseline_predictions(raw, meta, bundle)
    output.update(base)
    if set(output) != set(model_names):
        raise ValueError("Model roster differs from frozen protocol")
    prediction = prediction.join(pd.DataFrame(output, index=meta.index)[model_names])
    prediction["comparable_support"] = history.comparable_support
    prediction["historical_fallback"] = history.fallback.astype("str")
    validate_predictions(prediction, protocol)
    parity_rows = check_serving_parity(bundle, raw, prediction, protocol["rules"])
    overwrite_safe_parquet(prediction, PREDICTIONS)
    restored = pd.read_parquet(PREDICTIONS)
    pd.testing.assert_frame_equal(prediction, restored)
    exclusive_json(RECEIPT, {"created_at_utc": now(), "protocol_sha256": protocol["protocol_sha256"],
                             "sha256": digest(PREDICTIONS), "rows": len(restored),
                             "final_ids_sha256": protocol["final_ids_sha256"], "feature_dimensions": dimensions,
                             "inference_parity_rows_per_mode": parity_rows,
                             "targets_opened": False})
    print("Saved label-free forecasts", len(restored), "models", len(model_names), flush=True)


def overwrite_safe_parquet(frame, path):
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(".partial")
    frame.to_parquet(temp)
    temp.rename(path)


def validate_predictions(frame, protocol):
    models = protocol["rules"]["models"]
    if ("actual" in frame or "sale_price" in frame or not frame.index.is_unique
            or len(frame) != protocol["rules"]["rows"]
            or policy_digest(frame.index.tolist()) != protocol["final_ids_sha256"]
            or not frame.sale_date.dt.year.eq(protocol["rules"]["year"]).all()
            or not np.isfinite(frame[models].to_numpy()).all() or (frame[models] < 0).any().any()):
        raise ValueError("Final predictions violate the immutable label-free cohort")


def verified_predictions(protocol):
    receipt = read(RECEIPT)
    if (receipt["protocol_sha256"] != protocol["protocol_sha256"]
            or receipt["final_ids_sha256"] != protocol["final_ids_sha256"] or receipt["targets_opened"]
            or digest(PREDICTIONS) != receipt["sha256"]):
        raise ValueError("Saved pre-target predictions or protocol binding changed")
    frame = pd.read_parquet(PREDICTIONS)
    validate_predictions(frame, protocol)
    return frame, receipt


def open_targets(prediction, protocol, receipt):
    frame = pd.read_csv(PHASE / "restricted_cohort_manifest.csv")
    anchor = frame.loc[frame.role.eq("final") & frame.kind.eq("targets")].iloc[0]
    rel = "final/targets/cohort.parquet"
    path = (NYC / "restricted" / rel).absolute()
    if anchor.restricted_path != rel or path.resolve() != path:
        raise PermissionError("Unexpected target location")
    exclusive_json(ACCESS, {"status": "OPENED", "at_utc": now(), "rows": len(prediction),
                            "protocol_sha256": protocol["protocol_sha256"], "prediction_sha256": receipt["sha256"]})
    status("OPENED")
    if digest(path) != anchor.sha256:
        raise ValueError("Opened target digest did not match original seal")
    with duckdb.connect() as con:
        targets = con.read_parquet(str(path))
        if set(targets.columns) != {"transaction_id", "sale_price"}:
            raise ValueError("Unexpected restricted target schema")
        targets.create_view("target_rows")
        con.register("frozen_ids", pd.DataFrame({"transaction_id": prediction.index}))
        y = con.sql("SELECT transaction_id, sale_price FROM frozen_ids JOIN target_rows USING(transaction_id)").df()
    actual = y.set_index("transaction_id").sale_price
    if not actual.index.is_unique or set(actual.index) != set(prediction.index):
        raise ValueError("Restricted target IDs do not match forecasts")
    actual = actual.reindex(prediction.index)
    if not np.isfinite(actual).all() or not actual.ge(10000).all():
        raise ValueError("Invalid prices in frozen target membership")
    joined = prediction.assign(actual=actual)
    overwrite_safe_parquet(joined, JOINED)
    write(ACCESS, {**read(ACCESS), "sealed_target_sha256": anchor.sha256, "joined_sha256": digest(JOINED)})
    return joined


def evaluate_final():
    from src.phase12_reporting import build_reports

    protocol, bundle = verify_protocol()
    prediction, receipt = verified_predictions(protocol)
    if ACCESS.exists():
        access = read(ACCESS)
        if (access["status"] != "OPENED" or access["protocol_sha256"] != protocol["protocol_sha256"]
                or access["prediction_sha256"] != receipt["sha256"] or not JOINED.exists()
                or digest(JOINED) != access.get("joined_sha256")):
            raise PermissionError("The one-time evaluation is complete or cannot safely resume")
        joined = pd.read_parquet(JOINED)
        pd.testing.assert_frame_equal(joined.drop(columns="actual"), prediction)
    else:
        if read(STATE)["final_test_status"] != "RESERVED_OPERATIONAL_ACCESS_RECORDED":
            raise PermissionError("Final test is not sealed")
        joined = open_targets(prediction, protocol, receipt)
    build_reports(joined, protocol, bundle)
    write(ACCESS, {**read(ACCESS), "status": "EVALUATED", "evaluated_at_utc": now()})
    status("EVALUATED")
    print("Final evaluation completed", len(joined), "rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "predict-final", "evaluate-final"])
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        {"preflight": preflight, "predict-final": predict_final, "evaluate-final": evaluate_final}[args.command]()
