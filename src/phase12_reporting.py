"""Frozen aggregates and independent metric reconciliation for the final holdout."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.metrics import valuation_metrics
from src.phase03_clean import digest
from src.phase06_uncertainty import paired_intervals
from src.phase11_intervals import discrepancy
from src.phase11_training import read, write

REPORTS = Path("reports")
DETAIL = REPORTS / "phase12"


def groups(frame, rules, mode="full"):
    y = frame.actual
    yield "overall", "all", frame
    for field, series in (("borough", frame.borough_name), ("property_type", frame.property_type),
                          ("quarter", frame.sale_date.dt.to_period("Q").astype(str)),
                          ("historical_price_band", pd.cut(y, [-np.inf, *rules["price_bands"], np.inf])),
                          ("intrinsic_ood", frame[f"{mode}_warnings"].ne("[]").map({True: "warned", False: "unwarned"}))):
        for key, part in frame.groupby(series, observed=True):
            yield field, str(key), part
    for q in rules["tail_percentiles"]:
        cut = y.quantile(q, interpolation="linear")
        mask = y.le(cut) if q < .5 else y.ge(cut)
        percent = round(100 * (q if q < .5 else 1 - q))
        yield "actual_tail", f"{'bottom' if q < .5 else 'top'}_{percent}pct", frame.loc[mask]
    yield "actual_tail", "at_or_below_25k", frame.loc[y.le(25000)]
    yield "actual_tail", "above_2m", frame.loc[y.gt(2000000)]


def intervals(frame, protocol, bundle):
    rules = protocol["rules"]
    coverage, anomaly, warning_counts = [], [], []
    for mode, model in rules["interval_modes"].items():
        lo, hi = frame[f"{mode}_lower"], frame[f"{mode}_upper"]
        point = frame[model]
        for reason, count in frame[f"{mode}_warnings"].map(json.loads).explode().dropna().value_counts().items():
            warning_counts.append({"mode": mode, "reason": reason, "rows": int(count)})
        masks = {
            "outside_observed_calibration_year": frame.sale_date.dt.year.gt(2023),
            "limited_luxury_interval_coverage": hi.gt(bundle.support_policy["luxury_price"]) | frame.actual.gt(bundle.support_policy["luxury_price"]),
            "unsupported_extreme_low_price": point.le(bundle.support_policy["low_price"]) | frame.actual.le(bundle.support_policy["low_price"]),
            "limited_borough_interval_coverage": frame.borough_name.isin(bundle.support_policy["low_support_boroughs"]),
            "unit_count_and_property_type_disagree": frame.unit_count_and_property_type_disagree,
        }
        for reason, mask in masks.items():
            warning_counts.append({"mode": mode, "reason": reason, "rows": int(mask.sum())})
        any_warned = frame[f"{mode}_warnings"].ne("[]") | pd.DataFrame(masks).any(axis=1)
        delta = pd.DataFrame([
            discrepancy(p, y, a, b, False, bundle.rules["practical_gap_fraction"])
            for p, y, a, b in zip(point, frame.actual, lo, hi, strict=True)
        ], index=frame.index)
        common = frame.assign(covered=frame.actual.between(lo, hi), width=hi-lo,
                              below=frame.actual.lt(lo), above=frame.actual.gt(hi),
                              intrinsic_ood=frame[f"{mode}_warnings"].ne("[]"), deploy_warned=any_warned,
                              diagnostic_flag=delta.status,
                              deploy_flag=delta.status.mask(any_warned, "review_required"),
                              gap_pct=delta.gap_percent_of_estimate,
                              discrepancy_rank=delta.standardized_discrepancy)
        for kind, name, group in groups(common, rules, mode):
            if len(group) < rules["minimum_published_group"]:
                continue
            n, hit = len(group), int(group.covered.sum())
            ci = binomtest(hit, n).proportion_ci(method="wilson")
            coverage.append({"mode": mode, "group": kind, "segment": name, "rows": n, "covered": hit,
                             "coverage": hit/n, "wilson_low": ci.low, "wilson_high": ci.high,
                             "mean_width_usd": group.width.mean(), "median_width_usd": group.width.median(),
                             "width_p90_usd": group.width.quantile(.9), "below": int(group.below.sum()),
                             "above": int(group.above.sum()), "intrinsic_ood_rows": int(group.intrinsic_ood.sum()),
                             "serving_warning_rows": int(group.deploy_warned.sum()),
                             "small_sample": n < rules["small_group_caution"]})
            anomaly.append({"mode": mode, "group": kind, "segment": name, "rows": n,
                            "review_required": int(group.deploy_flag.eq("review_required").sum()),
                            "serving_above": int(group.deploy_flag.eq("potentially_above_estimate").sum()),
                            "serving_below": int(group.deploy_flag.eq("potentially_below_estimate").sum()),
                            "diagnostic_above": int(group.diagnostic_flag.eq("potentially_above_estimate").sum()),
                            "diagnostic_below": int(group.diagnostic_flag.eq("potentially_below_estimate").sum()),
                            "median_gap_pct": group.gap_pct.median(),
                            "median_standardized_gap": group.discrepancy_rank.median()})
    return pd.DataFrame(coverage), pd.DataFrame(anomaly), pd.DataFrame(warning_counts)


def emit(table, file):
    table.to_csv(file, index=False)


def figures(frame, segments):
    marks = []
    path = DETAIL / "figures"
    path.mkdir(exist_ok=True)
    y, p = np.log10(frame.actual), np.log10(frame.locked_ensemble)
    grid, xe, ye = np.histogram2d(y, p, bins=24)
    fig, ax = plt.subplots(figsize=(6.6, 5.4), layout="constrained")
    shown = np.ma.masked_less(grid.T, 5)
    image = ax.pcolormesh(xe, ye, shown, cmap="viridis")
    limits = [min(xe.min(), ye.min()), max(xe.max(), ye.max())]
    ax.plot(limits, limits, color="#ad3942", linestyle="--", linewidth=1.4)
    ax.set(xlabel="Observed sale price (log₁₀ USD)", ylabel="Locked estimate (log₁₀ USD)",
           title="2024 observed versus estimated prices")
    fig.colorbar(image, ax=ax, label="Sales per displayed bin")
    name = path / "observed_vs_predicted.png"
    fig.savefig(name, dpi=160)
    plt.close(fig)
    marks.append({"path": name.as_posix(), "sha256": digest(name), "input_rows": len(frame),
                  "displayed_rows": int(grid[grid >= 5].sum()), "method": "24×24 log-price bins, count ≥5"})
    debt = segments.query("model == 'locked_ensemble' and group == 'quarter'").copy()
    fig, ax = plt.subplots(figsize=(6.6, 4.3), layout="constrained")
    ax.bar(debt.segment, debt.median_bias / 1000, color="#345b83")
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set(title="Locked model signed error by 2024 quarter", ylabel="Median estimate minus sale (thousands USD)")
    name = path / "quarterly_residuals.png"
    fig.savefig(name, dpi=160)
    plt.close(fig)
    marks.append({"path": name.as_posix(), "sha256": digest(name), "input_rows": int(debt.rows.sum()),
                  "method": "Quarter-level median residual", "backing_table": "reports/final_segment_errors.csv"})
    write(DETAIL / "figure_manifest.json", marks)


def independent_metrics(frame, table):
    """Cross-check all benchmark metrics via different aggregations."""
    for row in table.itertuples():
        pairs = list(zip(frame.actual.to_numpy(float), frame[row.model].to_numpy(float), strict=True))
        y, p = np.array(pairs).T
        errors = p-y
        abs_errors = np.abs(errors)
        methods = {
            "rows": len(pairs), "mae": np.sum(abs_errors)/len(pairs),
            "rmse": np.linalg.norm(errors)/np.sqrt(len(pairs)),
            "rmsle": np.linalg.norm(np.log1p(p)-np.log1p(y))/np.sqrt(len(pairs)),
            "r2": 1-(np.linalg.norm(errors)/np.linalg.norm(y-np.mean(y)))**2,
            "mdape_pct": np.percentile(abs_errors/y, 50)*100, "mape_pct": np.sum(abs_errors/y)/len(pairs)*100,
            "bias": np.sum(errors)/len(pairs), "median_bias": np.percentile(errors, 50),
            "absolute_error_p90": np.percentile(abs_errors, 90), "absolute_error_p95": np.percentile(abs_errors, 95),
        }
        np.testing.assert_allclose([getattr(row, metric) for metric in methods], list(methods.values()),
                                   rtol=1e-10, atol=1e-8)


def development_comparison(table):
    candidate = pd.read_csv(REPORTS / "phase11/candidate_comparison.csv")
    candidate = candidate.query("period == '2022_context' and mode in ['full', 'limited']")
    locked = {"locked_ensemble": "geometry_acs_reduced_no_lightgbm", "limited_gbm": "limited_gbm",
              "stack_top5": "top5", "stack_boost4": "boost4"}
    baseline = pd.read_csv(REPORTS / "baseline_benchmark.csv").query("partition == 'independent_2022'").set_index("model")
    prior = pd.read_csv(REPORTS / "cv_benchmark.csv").query(
        "partition == 'independent_2022' and branch == 'phase07_common'").set_index("model")
    old = candidate.set_index("candidate")
    rows = []
    for row in table.itertuples():
        if row.model in locked:
            source, origin = old.loc[locked[row.model]], "Phase 11 context"
        elif row.model in baseline.index:
            source, origin = baseline.loc[row.model], "Phase 06"
        else:
            source, origin = prior.loc[row.model], "Phase 07"
        rows.append({"model": row.model, "earlier_evidence": origin, "rows_2022": int(source.rows),
                     "rows_2024": row.rows, "rmsle_2022": source.rmsle, "rmsle_2024": row.rmsle,
                     "delta_rmsle_descriptive": row.rmsle-source.rmsle, "mae_2022_usd": source.mae,
                     "mae_2024_usd": row.mae})
    return pd.DataFrame(rows)


def build_reports(frame, protocol, bundle):
    rules = protocol["rules"]
    benchmark = pd.DataFrame([{"model": name, **valuation_metrics(frame.actual, frame[name])}
                              for name in rules["models"]])
    emit(benchmark, REPORTS / "final_benchmark.csv")
    independent_metrics(frame, pd.read_csv(REPORTS / "final_benchmark.csv"))
    segments = pd.DataFrame([
        {"model": model, "group": kind, "segment": segment, **valuation_metrics(part.actual, part[model])}
        for model in rules["models"] for kind, segment, part in groups(frame, rules)
        if len(part) >= rules["minimum_published_group"]
    ])
    emit(segments, REPORTS / "final_segment_errors.csv")
    cover, anomaly, warnings = intervals(frame, protocol, bundle)
    emit(cover, REPORTS / "final_interval_coverage.csv")
    emit(anomaly, REPORTS / "final_anomalies.csv")
    emit(warnings, DETAIL / "warning_counts.csv")
    long = frame.reset_index().melt(id_vars=["transaction_id", "sale_date", "actual"],
        value_vars=rules["models"], var_name="model", value_name="predicted").assign(partition="2024_final")
    paired = paired_intervals(long, repetitions=rules["resamples"], seed=rules["bootstrap_seed"])
    paired = paired.loc[paired.model.eq(rules["reference_model"]) | paired.comparison.eq(rules["reference_model"])]
    emit(paired, DETAIL / "paired_comparisons.csv")
    emit(development_comparison(benchmark), DETAIL / "temporal_comparison.csv")
    comparables = frame.groupby("historical_fallback").agg(rows=("actual","size"),
                       median_comparables=("comparable_support", "median")).reset_index()
    emit(comparables, DETAIL / "comparable_support.csv")
    support = frame.groupby(["borough_name", "property_type"]).size().rename("rows").reset_index()
    emit(support, DETAIL / "final_population.csv")
    figures(frame, segments)
