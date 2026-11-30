"""Replay the 2023 forward check and audit fixed interval alternatives."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from src.phase03_clean import digest, policy_digest
from src.phase11_calibrate import anomaly_experiment, calibration_data as load_2023
from src.phase11_inference import ServingBundle
from src.phase11_intervals import bounds, conformal_quantile, evaluation, fit_intervals
from src.phase11_training import MODELS, PRIVATE, REPORTS, canonical_digest, read, write

FIT_END = pd.Timestamp("2023-07-01")
Q4 = pd.Timestamp("2023-10-01")
LUXURY_PROXY = 1_500_000


def partitions(frame, cut):
    fit, evaluation_rows = frame.loc[frame.sale_date.lt(cut)], frame.loc[frame.sale_date.ge(cut)]
    if (fit.empty or evaluation_rows.empty or not frame.index.is_unique
            or len(fit) + len(evaluation_rows) != len(frame)
            or fit.sale_date.max() >= evaluation_rows.sale_date.min()):
        raise ValueError("Calibration and evaluation must be chronologically disjoint")
    return fit, evaluation_rows


def alternatives(fit, test, rules):
    """Common Jan–Jun fitting rows. Bound selection uses observable scores only."""
    params = fit_intervals(fit, rules)
    yield "global", bounds(test, params, "global", rules)
    yield "disagreement_adaptive", bounds(test, params, "adaptive", rules)
    yield "borough", bounds(test, params, "borough", rules)
    proxy = fit.point.ge(LUXURY_PROXY)
    scores = abs(np.log1p(fit.actual) - np.log1p(fit.point))
    threshold = (conformal_quantile(scores[proxy], rules["coverage"])
                 if proxy.sum() >= rules["minimum_segment_rows"] else params["global"])
    q = np.where(test.point.ge(LUXURY_PROXY), threshold, params["global"])
    center = np.log1p(test.point)
    yield "predicted_luxury_tier", (np.maximum(0, np.expm1(center - q)), np.expm1(center + q))


def measure(frame, interval, method, mode, period):
    low, high = interval
    frame = frame.assign(below=frame.actual.lt(low), above=frame.actual.gt(high),
                         width=high-low)
    masks = {"all": np.ones(len(frame), bool), "above_2m": frame.actual.gt(2_000_000),
             "at_or_below_25k": frame.actual.le(25_000), "manhattan": frame.borough_name.eq("manhattan"),
             "brooklyn": frame.borough_name.eq("brooklyn")}
    for group, keep in masks.items():
        rows = frame.loc[keep]
        if rows.empty:
            continue
        successes = int((~(rows.below | rows.above)).sum())
        ci = binomtest(successes, len(rows)).proportion_ci(method="wilson")
        yield {"mode": mode, "period": period, "method": method, "group": group, "n": len(rows),
               "covered": successes, "coverage": successes/len(rows), "wilson_low": ci.low,
               "wilson_high": ci.high, "below": int(rows.below.sum()), "above": int(rows.above.sum()),
               "median_width_usd": rows.width.median(), "median_absolute_error_usd": abs(rows.point-rows.actual).median(),
               "median_point_bias_usd": (rows.point-rows.actual).median(),
               "below_luxury_proxy": int(rows.point.lt(LUXURY_PROXY).sum())}


def run():
    bundle = ServingBundle()
    rules = bundle.rules
    access_log = PRIVATE / "authorized_calibration_access.json"
    previous = access_log.read_bytes()
    try:
        X, y, meta = load_2023(bundle.lock)
    finally:
        # Retain the original binding's access record and log this access separately.
        (PRIVATE / "remediation_calibration_access.json").write_bytes(access_log.read_bytes())
        access_log.write_bytes(previous)
    result, audit, original, anomaly = [], {}, [], []
    for mode in ("full", "limited"):
        with threadpool_limits(limits=2):
            points, flags, _ = bundle.score(X, meta, mode)
        scores = points.assign(actual=y, warned=flags.is_ood_warned)
        path = PRIVATE / f"calibration_scores_{mode}.parquet"
        saved = pd.read_parquet(path)
        pd.testing.assert_index_equal(scores.index, saved.index)
        np.testing.assert_allclose(saved.spread, scores.spread, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(saved.signed_log1p_residual, np.log1p(y)-np.log1p(scores.point), atol=1e-10)
        pd.testing.assert_series_equal(saved.warned, scores.warned)
        assert fit_intervals(scores, rules) == bundle.intervals[mode]
        earlier, q4 = partitions(scores, Q4)
        fit, later = partitions(scores, FIT_END)
        q3, q4_experiment = partitions(later, Q4)
        clean_earlier = earlier.loc[~earlier.property_hash.isin(q4.property_hash)]
        clean_fit = fit.loc[~fit.property_hash.isin(later.property_hash)]
        original_parameters = fit_intervals(earlier, rules)
        original.extend({"mode": mode, **row} for row in evaluation(q4, original_parameters, rules, "2023_q4_forward"))
        anomaly.extend(anomaly_experiment(q4, original_parameters, mode, rules,
                                          bundle.lock["interval_methods"][mode], q4.warned, "2023_q4"))
        result.extend(measure(q4, bounds(q4, original_parameters, "global", rules),
                              "locked_global", mode, "q4_forward_disjoint"))
        result.extend(measure(q4, bounds(q4, fit_intervals(clean_earlier, rules), "global", rules),
                              "locked_global", mode, "q4_property_purged"))
        for period, cohort in (("q3_chronological_diagnostic", q3), ("q4_exploratory", q4_experiment)):
            for method, interval in alternatives(clean_fit, cohort, rules):
                result.extend(measure(cohort, interval, method, mode, period))
        audit[mode] = {
            "residual_sha256": digest(path),
            "fit_rows": len(earlier), "q4_rows": len(q4),
            "fit_ids_sha256": policy_digest(sorted(earlier.index)), "q4_ids_sha256": policy_digest(sorted(q4.index)),
            "overlapping_transaction_ids": len(earlier.index.intersection(q4.index)),
            "overlapping_property_groups": len(set(earlier.property_hash) & set(q4.property_hash)),
            "last_fit_date": str(earlier.sale_date.max().date()), "first_q4_date": str(q4.sale_date.min().date()),
            "property_purged_fit_rows": len(clean_earlier),
            "property_purged_fit_ids_sha256": policy_digest(sorted(clean_earlier.index)),
            "property_purged_fit_groups_overlapping_q4":
                len(set(clean_earlier.property_hash) & set(q4.property_hash)),
            "alternative_fit_rows": len(clean_fit),
            "alternative_luxury_proxy_fit_rows": int(clean_fit.point.ge(LUXURY_PROXY).sum()),
            "alternative_fit_groups_overlapping_evaluation":
                len(set(clean_fit.property_hash) & set(later.property_hash)),
            "alternative_q3_rows": len(q3),
        }
    frozen = pd.read_csv(REPORTS / "calibration_diagnostics.csv")
    pd.testing.assert_frame_equal(pd.DataFrame(original).reindex(columns=frozen.columns), frozen,
                                  check_exact=False, rtol=1e-9, atol=1e-9)
    frozen_anomaly = pd.read_csv(REPORTS / "anomaly_diagnostics.csv").query("period == '2023_q4'").reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.DataFrame(anomaly).reindex(columns=frozen_anomaly.columns), frozen_anomaly,
                                  check_exact=False, rtol=1e-9, atol=1e-9)
    pd.DataFrame(result).to_csv(REPORTS / "tail_coverage_review.csv", index=False)
    write(REPORTS / "forward_check_audit.json", {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "predictor_lock_sha256": bundle.lock["lock_sha256"],
        "parameters_sha256": canonical_digest(MODELS / "interval_parameters.json"),
        "independent_q4_reproduced": True, "both_mode_scores_and_anomalies_reproduced": True,
        "final_targets_opened": False, "modes": audit,
    })


if __name__ == "__main__":
    run()
