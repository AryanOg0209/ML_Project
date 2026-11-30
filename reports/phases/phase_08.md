# Phase 08 Verification Report

## Scope

Evaluated cross-model combinations across all nine verified Phase 07 candidate models (`ridge`, `pca_ridge`, `tree`, `forest`, `adaboost`, `gbm`, `xgboost`, `lightgbm`, `catboost`) using exclusively cached `2019–2021` out-of-fold predictions (`n = 34,201`; nested evaluation folds `2..5` `n = 24,608`) and frozen `2022` development validation (`n = 22,393`), alongside Phase 06 `comparables` and `local_median` baselines. Evaluated all `511` equal-weight nonempty subsets across both `dollar` and `log1p` scales (`1,022` runs), constrained convex simplex blends, regularized/robust/nonlinear stacking meta-models, observable-only Mixture-of-Experts (`predicted_tier`, `borough_name`, `property_type`), residual covariance/bias-variance decomposition, model disagreement dispersion, operational latency/size trade-offs, and `1,000`-resample calendar-week paired bootstrap intervals. `2023` calibration and `2024` final-test labels remained strictly sealed (`protected_targets_opened = false`).

## Outcome

- **Gate status**: **PASSED** (`198 passed, 15 subtests passed in 13.04s`, including all `7/7` Phase 08 invariant & artifact integrity tests in [`tests/test_phase08.py`](../../tests/test_phase08.py); `3` expected Phase 05 `ConstantInputWarning`s; `protected_targets_opened = false`).
- **Selected Phase 08 candidate** *(no global optimality claim)*: **`huber_log_stack_top5`** (`gbm`, `xgboost`, `lightgbm`, `forest`, `catboost` in `log1p` space via `HuberRegressor`; weights `0.5633`, `0.0864`, `-0.0110`, `0.3347`, `0.0456`, intercept `-0.1950`).
- **Performance vs. benchmarks**:
  - **Nested OOF (`folds 2..5`, `n = 24,608`)**: RMSLE **`0.377767`** (vs `single_gbm` `0.381265`, `comparables` `0.417288`), RMSE `$684,685`, MAE `$202,957`, MdAPE `10.92%`, `R² = 0.6666`; paired diff vs `single_gbm = -0.003498` (`95% CI [-0.004363, -0.002726]`).
  - **Frozen `2022` (`n = 22,393`)**: RMSLE **`0.431915`** (vs `single_gbm` `0.435374`, `comparables` `0.462150`), RMSE **`$708,705`** (vs `$752,077`), MAE **`$230,510`** (vs `$247,240`), MdAPE **`12.33%`** (vs `14.02%`), `R² = 0.6809` (vs `0.6406`); paired diff vs `single_gbm = -0.003458` (`95% CI [-0.004783, -0.002214]`).
  - Beats the lightweight RandomForest-free `boost4` stackers (`ridge_log_stack_boost4` `0.433779`, `huber_log_stack_boost4` `0.433961`) by more than `near_tie_rmsle = 0.001` (`-0.001864` / `-0.002046` on 2022 RMSLE).

## Commands & Checks Executed

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m src.cli ensemble-study --dry-run
.\.venv\Scripts\python.exe -m src.cli ensemble-study
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

- `ensemble-study --dry-run`: `DRY_RUN_OK` (`oof_rows=34201`, `v22_rows=22393`, `candidate_rules=74`, `protected_targets_opened=false`).
- `ensemble-study`: exited `0` in `52.98s` (`peak_working_set_bytes = 2,432,299,008`, `threads_limit = 2`); verified raw end-to-end reload & scoring of `selected_ensemble.joblib` on all `22,393` 2022 rows in `1.246s` with `max |diff| = 6.33e-08` USD vs cached predictions.
- `pytest -q -p no:cacheprovider`: **198 passed, 3 warnings, 15 subtests passed in 13.04s**.

## Key Verified Artifacts

| Artifact | Purpose | Key Verification Result |
| :--- | :--- | :--- |
| [`ensemble_decision.md`](../ensemble_decision.md) | Scientific comparison, residual correlation, MoE & selection rationale | Full observed tables, CIs & non-optimality framing |
| [`ensemble_candidates.csv`](../ensemble_candidates.csv) | 76 structured candidates across nested OOF & frozen 2022 | `huber_log_stack_top5` ranks #1 on 2022 (`0.431915`, `R² 0.6809`) |
| [`ensemble_weights.csv`](../ensemble_weights.csv) | Fold-by-fold nested OOF and full-OOF weights / intercepts / MoE regimes | Clean simplex & Huber/Ridge coefficients verified |
| [`subset_search_511.csv`](../phase08/subset_search_511.csv) | All 511 equal-weight subsets in `dollar` and `log1p` scales (`1,022` rows) | Best OOF equal subset `forest+gbm` (`0.433306` / `0.433681` 2022) |
| [`residual_correlation.csv`](../phase08/residual_correlation.csv) & [heatmap](../phase08/residual_correlation.png) | `9 × 9` OOF log1p & USD error correlations/covariances | Tree boost corr `0.97–0.98`; vs `ridge`/`adaboost` `0.91–0.92` |
| [`bias_variance_decomposition.csv`](../phase08/bias_variance_decomposition.csv) | Log-error `MSLE = bias² + var_blend` diversity gain | Convex top-5 reduces blend var by `0.003248` on 2022 |
| [`moe_diagnostics.csv`](../phase08/moe_diagnostics.csv) & [`segment_errors.csv`](../phase08/segment_errors.csv) | Observable-only MoE routing & Q1–Q5 / borough error breakdowns | `huber_log_stack_top5` cuts `Q5` RMSLE to `0.307418` (vs `0.343366` GBM) |
| [`disagreement_uncertainty.csv`](../phase08/disagreement_uncertainty.csv) | Inter-model spread (`boost4`/`top5`) vs realized `|log_error|` | Spearman `r = 0.1571` (2022 `boost4`); uncalibrated spread only |
| [`paired_intervals.csv`](../phase08/paired_intervals.csv) | 1,000-block bootstrap CIs on nested OOF & 2022 | Significant `huber_log_stack_top5` gain (`[-0.004783, -0.002214]`) |
| [`efficiency_tradeoff.png`](../phase08/efficiency_tradeoff.png) | 2022 RMSLE vs fit compute & constituent artifact MB | Visualizes `boost4` (`0.53 MB`) vs `top5` (`8.57 MB`) frontier |
| [`selected_ensemble.joblib`](../../models/nyc/phase08/selected_ensemble.joblib) & [`ensemble_registry.json`](../../models/nyc/phase08/ensemble_registry.json) | Lightweight `36.5 KB` serialized stacker linked to 5 SHA-256 Phase 07 models | End-to-end 2022 parity `6.33e-08` USD in `1.246s` |
| [`verification.json`](../phase08/verification.json) & [`resources.json`](../phase08/resources.json) | SHA-256 manifest of all CSV/PNG/MD/model/parquet outputs & resource profile | All hashes verified; `protected_targets_opened: false` |

## Traceability & Stopping Boundary

- Preserved frozen splits (`data/splits/phase04/verified/`), Phase 07 `0287fb804d7ca304` checkpoints, and sealed `2023`/`2024` targets.
- Phase 08 is complete and ready for user authorization before starting Phase 09 (post-hoc calibration, interval estimation, and market drift correction).
