"""The only Phase 11 entry point permitted to open 2023 price labels."""
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.phase02b import NYC, PHASE
from src.phase03_clean import digest, policy_digest
from src.phase05_study import ROOT
from src.phase11_inference import ServingBundle
from src.phase11_intervals import bounds, discrepancy, evaluation, fit_intervals
from src.phase11_training import MODELS, PRIVATE, REPORTS, canonical_digest, read, strict_manifest, write


def calibration_data(lock):
    training = strict_manifest(("train", "validation"))
    cal = strict_manifest(("calibration",))
    if (len(cal) != 17377 or not cal.sale_date.dt.year.eq(2023).all() or set(cal.index) & set(training.index)
            or set(cal.property_hash) & set(training.property_hash)
            or policy_digest(training.index.tolist()) != lock["training_id_hash"]
            or training.sale_date.max() >= cal.sale_date.min()):
        raise PermissionError("Calibration does not match the disjoint frozen 2023 role")
    relative = "calibration/2023_features.parquet"
    features = ROOT / relative
    expected = read(Path("reports/phase03/verification.json"))["sha256"][relative]
    if digest(features) != expected:
        raise ValueError("Invalid cleaned calibration feature file")
    X = pd.read_parquet(features).set_index("transaction_id", verify_integrity=True).loc[cal.index]
    if set(X) != set(lock["raw_feature_schema"]):
        raise ValueError("Calibration feature schema differs from lock")
    manifest = pd.read_csv(PHASE / "restricted_cohort_manifest.csv")
    anchor = manifest.loc[manifest.role.eq("calibration") & manifest.kind.eq("targets")].iloc[0]
    source = (NYC / "restricted" / "calibration" / "targets" / "cohort.parquet").absolute()
    if source.resolve() != source or anchor.restricted_path != "calibration/targets/cohort.parquet":
        raise PermissionError("Calibration path is redirected")
    write(PRIVATE / "authorized_calibration_access.json", {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "lock": lock["lock_sha256"],
        "role": "calibration", "year": 2023, "eligible_ids": len(cal), "final_targets_opened": False,
    })
    if digest(source) != anchor.sha256:
        raise ValueError("Calibration targets do not match the frozen manifest")
    with duckdb.connect() as con:
        targets = con.read_parquet(str(source))
        if set(targets.columns) != {"transaction_id", "sale_price"}:
            raise ValueError("Unexpected calibration target schema")
        targets.create_view("calibration_amounts")
        con.register("eligible", pd.DataFrame({"transaction_id": cal.index}))
        values = con.sql("SELECT t.transaction_id, sale_price FROM calibration_amounts t JOIN eligible USING(transaction_id)").df()
    y = values.set_index("transaction_id", verify_integrity=True).sale_price.reindex(cal.index)
    if y.isna().any() or not np.isfinite(y).all() or not y.ge(10000).all():
        raise ValueError("Calibration missing eligible recorded amounts")
    return X, y, cal


def anomaly_experiment(frame, parameters, mode, rules, method, warned, role):
    lows, highs = bounds(frame, parameters, method, rules)
    results = []
    injections = (("observed_sale", frame.actual.to_numpy()),) if role == "2023_q4" else (
        ("synthetic_low", 0.40 * frame.point.to_numpy()), ("synthetic_high", 1.75 * frame.point.to_numpy()),
        ("synthetic_no_gap", frame.point.to_numpy()))
    for kind, values in injections:
        outcomes = pd.DataFrame([
            discrepancy(point, value, low, high, alert, rules["practical_gap_fraction"])
            for point, value, low, high, alert in zip(frame.point, values, lows, highs, warned, strict=True)
        ], index=frame.index)
        subsets = {"overall": pd.Series(True, index=frame.index)}
        if role == "2023_q4":
            subsets["low_25k_or_less"] = frame.actual.le(25000)
            subsets["luxury_over_2m"] = frame.actual.gt(2000000)
        for name, keep in subsets.items():
            group = outcomes[keep]
            if group.empty:
                continue
            count = group.status.value_counts()
            results.append({"period": role, "mode": mode, "sample": kind, "segment": name,
                            "rows": len(group), "potentially_above": count.get("potentially_above_estimate", 0),
                            "potentially_below": count.get("potentially_below_estimate", 0),
                            "review_required": count.get("review_required", 0),
                            "median_gap_usd": group.gap_usd.median(),
                            "median_gap_percent": group.gap_percent_of_estimate.median()})
    return results


def review_tail_context(frame, X, bundle):
    if bundle.comparables is None:
        return []
    results = []
    for segment, candidate in (("low_25k_or_less", frame[frame.actual.le(25000)]),
                               ("luxury_over_2m", frame[frame.actual.gt(2000000)])):
        cases = candidate.assign(gap=(candidate.actual - candidate.point).abs()).nlargest(20, "gap")
        covered, observed_vs_median = 0, []
        for identity, row in cases.iterrows():
            matches = bundle.comparables.find(X.loc[identity], row.sale_date, row.borough_name,
                                               row.property_type, row.property_hash, identity)
            if matches:
                covered += 1
                observed_vs_median.append(row.actual / np.median([item["sale_price_usd"] for item in matches]))
        results.append({"segment": segment, "screened_scope": "NYC DOF 1–3 family",
                        "reviewed": len(cases), "sufficient_public_comparables": covered,
                        "median_observed_to_comparable_median": float(np.median(observed_vs_median))
                        if observed_vs_median else None})
    return results


def calibrate():
    binding = REPORTS / "calibration_binding.json"
    if binding.exists():
        raise FileExistsError("2023 calibration already bound to this run")
    bundle = ServingBundle(calibrated=False)
    lock, rules = bundle.lock, bundle.rules
    score_path = PRIVATE / "development/selected_scores.parquet"
    if digest(score_path) != lock["development_scores_sha256"]:
        raise ValueError("Development diagnostic scores changed after lock")
    # Earliest legal label access occurs only after load-time lock validation.
    X, y, meta = calibration_data(lock)
    cut = pd.Timestamp(rules["prospective_calibration_check_start"])
    development = pd.read_parquet(score_path)
    final_parameters, metrics, anomalies, tail_review = {}, [], [], []
    for mode in lock["interval_modes"]:
        points, flags, _ = bundle.score(X, meta, mode)
        scores = points.assign(actual=y, warned=flags.is_ood_warned)
        early = scores[scores.sale_date.lt(cut)]
        later = scores[scores.sale_date.ge(cut)]
        preliminary = fit_intervals(early, rules)
        method = lock["interval_methods"][mode]
        metrics.extend({**row, "mode": mode} for row in evaluation(later, preliminary, rules, "2023_q4_forward"))
        full = fit_intervals(scores, rules)
        final_parameters[mode] = full
        residual = np.log1p(y) - np.log1p(scores.point)
        scores[["spread", "warned"]].assign(signed_log1p_residual=residual).to_parquet(
            PRIVATE / f"calibration_scores_{mode}.parquet")
        anomalies.extend(anomaly_experiment(later, preliminary, mode, rules, method,
                                            later.warned, "2023_q4"))
        if mode == "full":
            tail_review = review_tail_context(later, X, bundle)
        dev_mode = "full" if mode == "full" else "dedicated" if lock["limited"] == "limited_gbm" else "masked"
        dev = development.loc[dev_mode]
        first, last = dev[dev.fold.isin(["2", "3", "4"])], dev[dev.fold.eq("5")]
        anomalies.extend(anomaly_experiment(last, fit_intervals(first, rules), mode, rules,
                                            method, np.zeros(len(last), dtype=bool), "development_synthetic"))
    REPORTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(REPORTS / "calibration_diagnostics.csv", index=False)
    pd.DataFrame(anomalies).to_csv(REPORTS / "anomaly_diagnostics.csv", index=False)
    write(REPORTS / "tail_context_review.json", tail_review)
    parameter_file = MODELS / "interval_parameters.json"
    write(parameter_file, final_parameters)
    write(binding, {"predictor_lock_sha256": lock["lock_sha256"], "parameters_sha256": canonical_digest(parameter_file),
                    "calibration_access_utc": read(PRIVATE / "authorized_calibration_access.json")["timestamp_utc"],
                    "calibration_rows": len(meta), "calibration_id_sha256": policy_digest(meta.index.tolist()),
                    "prospective_fit_rows": int(meta.sale_date.lt(cut).sum()),
                    "prospective_eval_rows": int(meta.sale_date.ge(cut).sum()),
                    "diagnostics_sha256": digest(REPORTS / "calibration_diagnostics.csv"),
                    "final_targets_opened": False, "point_correction": "none"})
    print("2023 calibration rows", len(meta), "Q4 forward rows", int(meta.sale_date.ge(cut).sum()), flush=True)
