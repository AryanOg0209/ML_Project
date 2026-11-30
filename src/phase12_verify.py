"""Verify public tables using only the already joined private snapshot."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.metrics import valuation_metrics
from src.phase03_clean import digest
from src.phase11_training import canonical_digest, read, write
from src.phase12_evaluation import ACCESS, JOINED, PUBLIC, STATE, verified_predictions, verify_protocol
from src.phase12_reporting import REPORTS, independent_metrics


def usd(value):
    return ("-$" if value < 0 else "$") + f"{abs(value):,.0f}"


def check_tables(frame, benchmark):
    independent_metrics(frame, benchmark)
    segments = pd.read_csv(REPORTS / "final_segment_errors.csv")
    keys = {"borough": frame.borough_name, "quarter": frame.sale_date.dt.to_period("Q").astype(str),
            "property_type": frame.property_type}
    for row in segments[segments.group.isin(keys)].itertuples():
        chosen = frame.loc[keys[row.group].eq(row.segment)]
        scores = valuation_metrics(chosen.actual, chosen[row.model])
        assert len(chosen) == row.rows
        np.testing.assert_allclose([scores["mae"], scores["rmsle"]], [row.mae, row.rmsle], rtol=1e-10)
    coverage = pd.read_csv(REPORTS / "final_interval_coverage.csv")
    anomalies = pd.read_csv(REPORTS / "final_anomalies.csv")
    for row in coverage.query("group == 'overall'").itertuples():
        low, upp = frame[f"{row.mode}_lower"], frame[f"{row.mode}_upper"]
        below, above = frame.actual.lt(low), frame.actual.gt(upp)
        assert int(below.sum()) == row.below and int(above.sum()) == row.above
        assert int((~(below | above)).sum()) == row.covered and len(frame) == row.rows
        assert np.isclose((upp-low).median(), row.median_width_usd)
        a = anomalies.loc[anomalies.group.eq("overall") & anomalies["mode"].eq(row.mode)].iloc[0]
        model = "locked_ensemble" if row.mode == "full" else "limited_gbm"
        pct = (frame.actual-frame[model])/frame[model]
        assert a.review_required == len(frame) and a.serving_above == a.serving_below == 0
        assert a.diagnostic_above == int((above & pct.gt(.1)).sum())
        assert a.diagnostic_below == int((below & pct.lt(-.1)).sum())
    indexed = benchmark.set_index("model")
    paired = pd.read_csv(PUBLIC / "paired_comparisons.csv")
    for row in paired.itertuples():
        difference = indexed.loc[row.model, row.metric] - indexed.loc[row.comparison, row.metric]
        assert np.isclose(row.difference, difference, rtol=1e-9, atol=1e-8)
    for plot in read(PUBLIC / "figure_manifest.json"):
        assert digest(Path(plot["path"])) == plot["sha256"] and plot["input_rows"] == len(frame)
        with Image.open(plot["path"]) as canvas:
            canvas.verify()
        if "displayed_rows" in plot:
            bins = np.histogram2d(np.log10(frame.actual), np.log10(frame.locked_ensemble), bins=24)[0]
            assert int(np.sum(bins[bins >= 5])) == plot["displayed_rows"]
    return coverage, anomalies, paired


def report(protocol, receipt, access, benchmark, coverage, anomalies, paired, tests):
    rows = "\n".join(
        f"| {r.model} | {r.rmsle:.5f} | {usd(r.rmse)} | {usd(r.mae)} | {r.mdape_pct:.2f}% | "
        f"{r.mape_pct:.2f}% | {r.r2:.4f} | {usd(r.bias)} |" for r in benchmark.itertuples())
    shown = coverage[coverage.group.isin(["overall", "borough"]) | coverage.segment.isin(["above_2m", "at_or_below_25k"])]
    coverage_rows = "\n".join(
        f"| {r.mode} | {r.segment} | {r.covered:,}/{r.rows:,} | {r.coverage:.2%} | "
        f"{r.wilson_low:.1%}–{r.wilson_high:.1%} | {usd(r.median_width_usd)} | {r.below:,} / {r.above:,} |"
        for r in shown.itertuples())
    effects = []
    for other in ("limited_gbm", "stack_top5", "stack_boost4", "gbm", "comparables"):
        for metric in ("rmsle", "mae"):
            row = paired.query("metric == @metric and (model == @other or comparison == @other)").iloc[0]
            diff, low, high = (row.difference, row.ci_lower, row.ci_upper) if row.model == "locked_ensemble" else (
                -row.difference, -row.ci_upper, -row.ci_lower)
            fmt = (lambda n: f"{n:+.5f}") if metric == "rmsle" else usd
            effects.append(f"| {other} | {metric} | {fmt(diff)} | {fmt(low)} to {fmt(high)} |")
    contrasts = "\n".join(effects)
    main = pd.read_csv(PUBLIC / "temporal_comparison.csv").set_index("model").loc["locked_ensemble"]
    ood = coverage.query("group == 'overall'").set_index("mode")
    alerts = anomalies.query("group == 'overall'").set_index("mode")
    dims = receipt["feature_dimensions"]
    body = f"""# Phase 12 independent final evaluation

The Phase 11 predictor, preprocessing, coefficients and interval calibration stayed frozen. All **{receipt['rows']:,}** forecasts for **{len(benchmark)}** methods were saved before the one-time target access. The prediction timestamp was {receipt['created_at_utc']} and target access started at {access['at_utc']}. [Protocol and hashes](phase12/protocol_lock.json) · [Prediction receipt](phase12/prediction_lock.json) · [Access ledger](phase12/target_access.json)

## Final benchmark

All methods use identical 2024 membership. Errors and prices are nominal USD. Signed bias is estimate minus recorded sale. The table follows the predeclared model order.

| Model | RMSLE | RMSE | MAE | MdAPE | MAPE | R² | Mean bias |
|---|---:|---:|---:|---:|---:|---:|---:|
{rows}

The CSV adds error quantiles, median bias and other diagnostics. Large low-end percentage errors can be amplified by small recorded amounts. Extreme comparator errors stay in the results. [Benchmark](final_benchmark.csv) · [Property, time and price slices](final_segment_errors.csv)

## Paired comparisons and temporal generalization

Effects subtract the comparator's metric from the locked model's metric. The pointwise 95% intervals use {protocol['rules']['resamples']:,} shared calendar-week bootstrap draws. They preserve pairing within 2024 and have no multiple-comparison adjustment. Large intervals may reflect unusual sale amounts and concentration in particular weeks.

| Comparator | Metric | Locked minus comparator | 95% interval |
|---|---|---:|---:|
{contrasts}

The corresponding 2022 development run reported {main.rmsle_2022:.5f} RMSLE and {usd(main.mae_2022_usd)} MAE. The final run measured {main.rmsle_2024:.5f} and {usd(main.mae_2024_usd)}. This is a descriptive contrast across different cohorts and training horizons. Prices have no inflation adjustment. The comparison cannot separate market change from composition or training-window effects. [Paired results](phase12/paired_comparisons.csv) · [Earlier figures by method](phase12/temporal_comparison.csv)

## Prediction intervals and review

The full and limited modes retain their separate 80% nominal global intervals fitted on 2023. The independent 2024 evaluation measures these exact bounds. Wilson ranges describe binomial sampling variation and can be optimistic under temporal or property dependence. Slices below the frozen publication threshold are omitted. Verified distressed transactions and independent market appraisals are unavailable.

| Mode | Group | Covered / total | Coverage | Wilson 95% | Median width | Below / above |
|---|---|---:|---:|---:|---:|---:|
{coverage_rows}

Intrinsic OOD warnings occurred for {int(ood.loc['full'].intrinsic_ood_rows):,} full and {int(ood.loc['limited'].intrinsic_ood_rows):,} limited predictions. The frozen serving policy warns on every 2024 request because it follows the observed calibration year. All observed-sale comparisons were therefore routed to review. Unsuppressed diagnostic flags counted {int(alerts.loc['full'].diagnostic_above):,} above and {int(alerts.loc['full'].diagnostic_below):,} below for full mode, and {int(alerts.loc['limited'].diagnostic_above):,} above and {int(alerts.loc['limited'].diagnostic_below):,} below for limited mode. These counts describe price gaps and interval exceedance. Luxury and extreme low-price slices provide aggregate review examples without disclosing individual sales. [Intervals](final_interval_coverage.csv) · [Review counts](final_anomalies.csv) · [Warning reasons](phase12/warning_counts.csv)

## Cohort and preprocessing

Phase 03 verified {protocol['dataset_rows']:,} real NYC transactions and {protocol['dataset_features']} meaningful fields. Phase 11 used {protocol['training_rows']:,} strict development records from {protocol['training_date_range'][0]} through {protocol['training_date_range'][1]} and {protocol['calibration_rows']:,} disjoint 2023 calibration records. The 2024 cohort spans {protocol['final_date_range'][0]} through {protocol['final_date_range'][1]} and the frozen manifest excludes properties shared across roles. [Cleaning evidence](phase03/verification.json) · [Frozen split](phase04/verification.json) · [Final composition](phase12/final_population.csv)

The locked stack uses {dims['locked_ensemble']['raw']} raw model fields and {dims['locked_ensemble']['encoded']} encoded columns per constituent. The full individual models use {dims['gbm']['raw']} fields and {dims['gbm']['encoded']} encoded columns. PCA Ridge keeps {dims['pca_ridge']['estimator']} components. Limited mode uses {dims['limited_gbm']['raw']} supplied or derived fields and {dims['limited_gbm']['encoded']} encoded columns. Fitted imputation, one-hot encoding and Box–Cox pipelines came from the Phase 11 lock. The two unfitted linear Phase 06 baseline recipes were instantiated only on legal development data before targets opened. Dated historical comparisons use same-parcel exclusion and their prior fallback rules. Transfer beyond supported NYC properties remains unverified. Legacy Ames results belong to a separate prototype. [Leakage audit](phase03/feature_leakage_audit.csv) · [Fallback counts](phase12/comparable_support.csv) · [Prior model efficiency](efficiency.csv)

The figures aggregate rather than expose individual sales. The saved forecasts, benchmark, key subgroup slices, interval totals, paired point contrasts and plots passed reconciliation. [Observed versus predicted](phase12/figures/observed_vs_predicted.png) · [Quarterly residuals](phase12/figures/quarterly_residuals.png) · [Figure manifest](phase12/figure_manifest.json)

T21 and the full regression suite passed. {tests} Phase 13 remains unstarted.
"""
    (REPORTS / "final_evaluation.md").write_text(body, encoding="utf8")


def verify():
    protocol, _ = verify_protocol()
    forecasts, receipt = verified_predictions(protocol)
    access = read(ACCESS)
    if (access["status"] != "EVALUATED" or digest(JOINED) != access["joined_sha256"]
            or access["prediction_sha256"] != receipt["sha256"] or access["at_utc"] <= receipt["created_at_utc"]):
        raise ValueError("One-time access or snapshot failed verification")
    frame = pd.read_parquet(JOINED)
    pd.testing.assert_frame_equal(frame.drop(columns="actual"), forecasts)
    benchmark = pd.read_csv(REPORTS / "final_benchmark.csv")
    if benchmark.model.tolist() != protocol["rules"]["models"]:
        raise ValueError("Incomplete comparator list")
    coverage, anomalies, paired = check_tables(frame, benchmark)
    tests = (PUBLIC / "regression_tests.txt").read_text(encoding="utf-8-sig").splitlines()[-1]
    if "222 passed" not in tests or "failed" in tests or "skipped" in tests:
        raise ValueError("Final regression gate did not pass")
    report(protocol, receipt, access, benchmark, coverage, anomalies, paired, tests)
    state = read(STATE)
    if state["phases"]["13"]["status"] != "NOT_STARTED":
        raise ValueError("Phase 13 was started outside this evaluation")
    state["active_phase"] = "12"
    state["phases"]["12"].update({
        "status": "COMPLETE",
        "completed_tasks": ["Verified prerequisites and froze the protocol",
                            "Saved and hashed the label-free 2024 predictions",
                            "Opened final targets once and reconciled the frozen evaluation"],
        "tests": [{"id": "T21", "status": "PASS", "summary": tests, "evidence": "reports/phase12/regression_tests.txt"}],
        "artifacts": ["reports/final_evaluation.md", "reports/final_benchmark.csv", "reports/final_predictions.parquet",
                      "reports/final_interval_coverage.csv", "reports/final_anomalies.csv", "reports/phase12/verification.json"],
        "blockers": [],
    })
    state["next_action"] = "Await explicit Phase 13 authorization. Preserve Phase 12 without further final-target access."
    state["final_test_access_audit"] += " Phase 12 opened 2024 targets once after hashing forecasts and completed frozen evaluation."
    write(STATE, state)
    files = [*REPORTS.glob("final_*.csv"), REPORTS / "final_evaluation.md",
             *(p for p in PUBLIC.glob("*") if p.is_file() and p.name != "verification.json")]
    write(PUBLIC / "verification.json", {
        "T21": "PASS", "prediction_rows": len(frame), "models": len(benchmark),
        "protocol_sha256": protocol["protocol_sha256"], "predictions_sha256": receipt["sha256"],
        "joined_private_sha256": access["joined_sha256"], "final_test_status": "EVALUATED",
        "benchmark_and_figures_reconciled": True, "full_regression_suite": tests, "phase13_started": False,
        "aggregate_artifact_canonical_hashes": {p.as_posix(): canonical_digest(p) for p in files},
    })
    print("T21 verified against immutable forecasts and saved evaluation tables.")


if __name__ == "__main__":
    verify()
