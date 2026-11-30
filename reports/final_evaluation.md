# Phase 12 independent final evaluation

The Phase 11 predictor, preprocessing, coefficients and interval calibration stayed frozen. All **10,373** forecasts for **19** methods were saved before the one-time target access. The prediction timestamp was 2026-11-30T16:43:41.359586+00:00 and target access started at 2026-11-30T16:44:33.188740+00:00. [Protocol and hashes](phase12/protocol_lock.json) · [Prediction receipt](phase12/prediction_lock.json) · [Access ledger](phase12/target_access.json)

## Final benchmark

All methods use identical 2024 membership. Errors and prices are nominal USD. Signed bias is estimate minus recorded sale. The table follows the predeclared model order.

| Model | RMSLE | RMSE | MAE | MdAPE | MAPE | R² | Mean bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| locked_ensemble | 0.46605 | $920,379 | $263,626 | 13.50% | 56.95% | 0.6098 | -$27,125 |
| limited_gbm | 0.46798 | $987,394 | $288,443 | 16.72% | 55.20% | 0.5509 | -$118,756 |
| stack_top5 | 0.47557 | $944,397 | $270,600 | 13.77% | 59.53% | 0.5892 | $2,337 |
| stack_boost4 | 0.47917 | $963,630 | $276,297 | 14.06% | 60.48% | 0.5723 | $9,888 |
| ridge | 0.49512 | $1,103,065 | $321,495 | 18.35% | 61.56% | 0.4395 | -$47,377 |
| pca_ridge | 0.50398 | $1,082,166 | $329,514 | 19.05% | 63.30% | 0.4606 | -$39,875 |
| tree | 0.50409 | $1,083,053 | $338,024 | 20.50% | 58.74% | 0.4597 | -$133,005 |
| forest | 0.46826 | $966,723 | $289,252 | 17.53% | 54.17% | 0.5695 | -$131,778 |
| adaboost | 0.52926 | $1,128,728 | $380,479 | 25.46% | 55.20% | 0.4131 | -$270,243 |
| gbm | 0.47282 | $995,709 | $281,956 | 14.91% | 57.68% | 0.5433 | -$51,151 |
| xgboost | 0.46934 | $1,002,626 | $288,256 | 16.80% | 55.03% | 0.5369 | -$115,859 |
| lightgbm | 0.47018 | $991,700 | $288,783 | 17.13% | 55.78% | 0.5470 | -$109,897 |
| catboost | 0.46909 | $1,029,999 | $287,872 | 16.59% | 55.66% | 0.5113 | -$93,091 |
| global_mean | 0.65223 | $1,476,897 | $490,423 | 33.39% | 80.26% | -0.0047 | -$101,391 |
| global_median | 0.64784 | $1,505,274 | $477,517 | 27.80% | 62.39% | -0.0437 | -$308,067 |
| local_median | 0.50582 | $1,121,081 | $342,756 | 20.22% | 57.53% | 0.4211 | -$140,512 |
| comparables | 0.49005 | $1,020,885 | $313,693 | 19.32% | 57.34% | 0.5199 | -$119,546 |
| core_ols | 0.93644 | $1,238,812 | $461,768 | 31.77% | 76.26% | 0.2931 | -$75,482 |
| full_ridge | 0.49501 | $1,102,576 | $321,589 | 18.35% | 61.54% | 0.4400 | -$47,049 |

The CSV adds error quantiles, median bias and other diagnostics. Large low-end percentage errors can be amplified by small recorded amounts. Extreme comparator errors stay in the results. [Benchmark](final_benchmark.csv) · [Property, time and price slices](final_segment_errors.csv)

## Paired comparisons and temporal generalization

Effects subtract the comparator's metric from the locked model's metric. The pointwise 95% intervals use 2,000 shared calendar-week bootstrap draws. They preserve pairing within 2024 and have no multiple-comparison adjustment. Large intervals may reflect unusual sale amounts and concentration in particular weeks.

| Comparator | Metric | Locked minus comparator | 95% interval |
|---|---|---:|---:|
| limited_gbm | rmsle | -0.00193 | -0.00442 to +0.00048 |
| limited_gbm | mae | -$24,817 | -$29,780 to -$19,944 |
| stack_top5 | rmsle | -0.00951 | -0.01199 to -0.00710 |
| stack_top5 | mae | -$6,974 | -$10,194 to -$3,953 |
| stack_boost4 | rmsle | -0.01312 | -0.01567 to -0.01053 |
| stack_boost4 | mae | -$12,671 | -$16,200 to -$9,361 |
| gbm | rmsle | -0.00676 | -0.00897 to -0.00454 |
| gbm | mae | -$18,330 | -$22,339 to -$14,557 |
| comparables | rmsle | -0.02400 | -0.03030 to -0.01814 |
| comparables | mae | -$50,067 | -$57,439 to -$42,910 |

The corresponding 2022 development run reported 0.43030 RMSLE and $229,630 MAE. The final run measured 0.46605 and $263,626. This is a descriptive contrast across different cohorts and training horizons. Prices have no inflation adjustment. The comparison cannot separate market change from composition or training-window effects. [Paired results](phase12/paired_comparisons.csv) · [Earlier figures by method](phase12/temporal_comparison.csv)

The locked stack had the lowest observed RMSLE and MAE among the 19 methods. Its paired RMSLE interval against the limited GBM crossed zero, while its MAE interval favored the full stack. The paired RMSLE intervals against the top-five stack and comparable-sales baseline favored the locked stack. Core OLS clipped 26 predictions to zero under its existing rule. The evaluation retains those errors and the development selection.

The 2024 cohort has uneven quarter support. Q3 contains 122 sales and Q4 contains 4,893. The signed residual figure shows a shift toward lower estimates relative to sales in the second half of the year. Quarter differences combine market effects with changes in the eligible sample and should be interpreted descriptively. [Quarterly errors](final_segment_errors.csv) · [Residual figure](phase12/figures/quarterly_residuals.png)

## Prediction intervals and review

The full and limited modes retain their separate 80% nominal global intervals fitted on 2023. The independent 2024 evaluation measures these exact bounds. Wilson ranges describe binomial sampling variation and can be optimistic under temporal or property dependence. Slices below the frozen publication threshold are omitted. Verified distressed transactions and independent market appraisals are unavailable.

| Mode | Group | Covered / total | Coverage | Wilson 95% | Median width | Below / above |
|---|---|---:|---:|---:|---:|---:|
| full | all | 8,062/10,373 | 77.72% | 76.9%–78.5% | $515,447 | 1,520 / 791 |
| full | bronx | 867/1,114 | 77.83% | 75.3%–80.2% | $449,691 | 170 / 77 |
| full | brooklyn | 2,073/2,948 | 70.32% | 68.6%–71.9% | $703,316 | 519 / 356 |
| full | manhattan | 65/116 | 56.03% | 47.0%–64.7% | $3,274,231 | 33 / 18 |
| full | queens | 3,405/4,257 | 79.99% | 78.8%–81.2% | $525,829 | 597 / 255 |
| full | staten_island | 1,652/1,938 | 85.24% | 83.6%–86.8% | $406,630 | 201 / 85 |
| full | at_or_below_25k | 0/34 | 0.00% | 0.0%–10.2% | $448,009 | 34 / 0 |
| full | above_2m | 307/621 | 49.44% | 45.5%–53.4% | $1,348,367 | 29 / 285 |
| limited | all | 7,949/10,373 | 76.63% | 75.8%–77.4% | $500,236 | 1,147 / 1,277 |
| limited | bronx | 857/1,114 | 76.93% | 74.4%–79.3% | $434,929 | 124 / 133 |
| limited | brooklyn | 2,059/2,948 | 69.84% | 68.2%–71.5% | $679,814 | 381 / 508 |
| limited | manhattan | 56/116 | 48.28% | 39.4%–57.3% | $3,196,709 | 26 / 34 |
| limited | queens | 3,369/4,257 | 79.14% | 77.9%–80.3% | $509,062 | 462 / 426 |
| limited | staten_island | 1,608/1,938 | 82.97% | 81.2%–84.6% | $392,602 | 154 / 176 |
| limited | at_or_below_25k | 0/34 | 0.00% | 0.0%–10.2% | $420,876 | 34 / 0 |
| limited | above_2m | 236/621 | 38.00% | 34.3%–41.9% | $1,245,710 | 16 / 369 |

Intrinsic OOD warnings occurred for 491 full and 144 limited predictions. The frozen serving policy warns on every 2024 request because it follows the observed calibration year. All observed-sale comparisons were therefore routed to review. Unsuppressed diagnostic flags counted 791 above and 1,520 below for full mode, and 1,277 above and 1,147 below for limited mode. These counts describe price gaps and interval exceedance. Luxury and extreme low-price slices provide aggregate review examples without disclosing individual sales. [Intervals](final_interval_coverage.csv) · [Review counts](final_anomalies.csv) · [Warning reasons](phase12/warning_counts.csv)

Full-mode coverage fell from 80.85% in the Phase 11 Q4 forward check to 77.72% in 2024. Limited coverage fell from 80.49% to 76.63%. These are descriptive comparisons because the earlier check used thresholds fitted through September 2023 and the final evaluation used thresholds fitted on the full year. Within 2024, full-mode coverage was 80.94% for single-family, 74.59% for two-family and 73.08% for three-family properties. For the intrinsically warned full-mode group, coverage was 62.93% and MAE was $923,571. For the unflagged group, coverage was 78.46% and MAE was $230,836. This association describes the warning screen's observed separation on this cohort. [Phase 11 comparison](calibration_report.md) · [Property type, quarter and OOD slices](final_interval_coverage.csv)

Luxury misses were concentrated above the interval. Of the 314 full-mode misses above $2 million, 285 exceeded the upper bound. The median signed point error in this group was about −$676,000. All 34 transactions at or below $25,000 fell below the interval, with a median point overestimate of about $716,000. Both patterns warrant review of transaction circumstances and property-level support. [Tail errors](final_segment_errors.csv)

## Cohort and preprocessing

Phase 03 verified 106,270 real NYC transactions and 59 meaningful fields. Phase 11 used 73,299 strict development records from 2019-08-11 through 2022-12-31 and 17,377 disjoint 2023 calibration records. The 2024 cohort spans 2024-01-01 through 2024-12-31 and the frozen manifest excludes properties shared across roles. [Cleaning evidence](phase03/verification.json) · [Frozen split](phase04/verification.json) · [Final composition](phase12/final_population.csv)

The locked stack uses 30 raw model fields and 155 encoded columns per constituent. The full individual models use 59 fields and 184 encoded columns. PCA Ridge keeps 78 components. Limited mode uses 11 supplied or derived fields and 22 encoded columns. Fitted imputation, one-hot encoding and Box–Cox pipelines came from the Phase 11 lock. The two unfitted linear Phase 06 baseline recipes were instantiated only on legal development data before targets opened. Dated historical comparisons use same-parcel exclusion and their prior fallback rules. Transfer beyond supported NYC properties remains unverified. Legacy Ames results belong to a separate prototype. [Leakage audit](phase03/feature_leakage_audit.csv) · [Fallback counts](phase12/comparable_support.csv) · [Prior model efficiency](efficiency.csv)

The figures aggregate rather than expose individual sales. The saved forecasts, benchmark, key subgroup slices, interval totals, paired point contrasts and plots passed reconciliation. [Observed versus predicted](phase12/figures/observed_vs_predicted.png) · [Quarterly residuals](phase12/figures/quarterly_residuals.png) · [Figure manifest](phase12/figure_manifest.json)

T21 and the full regression suite passed with 222 tests and 15 subtests. A Parquet type mismatch prevented the first forecast attempt from issuing a receipt while the targets were sealed. The verified rerun matched the earlier label-free draft within the recorded numerical tolerance. After evaluation, the legacy state-schema test was extended to verify the masterplan's OPENED and EVALUATED transitions against their receipts. Forecasts, results and the target-access ledger were unchanged by that test update. Phase 13 remains unstarted. [Post-evaluation tests](phase12/post_evaluation_tests.txt) · [Serialization record](phase12/preflight_serialization_retry.json) · [Forecast reconciliation](phase12/preopen_reconciliation.json) · [Harness update evidence](phase12/post_evaluation_harness_retry.json)
