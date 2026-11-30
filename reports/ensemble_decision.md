# Phase 08 Cross-Model Ensemble & Model Selection Decision

## 1. Executive Summary & Selection Outcome

- **No Global-Optimality Claim**: All comparisons below evaluate a finite set of candidate combination rules constructed strictly on frozen `2019–2021` out-of-fold base predictions (`n = 34,201`, nested evaluation on folds `2..5` `n = 24,608`) and verified once against frozen `2022` development validation (`n = 22,393`), with `2023` calibration and `2024` final-test labels completely sealed (`protected_targets_opened = false`).
- **Selected Phase 08 Ensemble**: **`huber_log_stack_top5`** (`gbm+xgboost+lightgbm+forest+catboost`, `log` space; weights: `gbm`=0.5633, `xgboost`=0.0864, `forest`=0.3347, `catboost`=0.0456).
  - **Rationale**: huber_log_stack_top5 achieves the lowest independent 2022 RMSLE (0.431915 vs single_gbm 0.435374) with consistent nested OOF performance (0.377767 vs 0.381265).
  - **Accuracy**: Nested OOF RMSLE **`0.377767`** (vs `single_gbm` `0.381265` and `comparables` `0.417288`), independent 2022 RMSLE **`0.431915`** (vs `single_gbm` `0.435374`, `comparables` `0.462150`), 2022 MAE **`$230,510`**, RMSE **`$708,705`**, `R² = 0.6809`.
  - **Paired Statistical Significance (`1,000` week-block bootstrap)**:
    - Nested OOF: `huber_log_stack_top5 - single_gbm` = `-0.003498` (`95% CI [-0.004363, -0.002726]`, `53` week blocks)
    - Independent 2022: `huber_log_stack_top5 - single_gbm` = `-0.003458` (`95% CI [-0.004783, -0.002214]`, `53` week blocks)
- **Lowest-RMSLE 2022 Candidate**: `huber_log_stack_top5` (`gbm`=0.5633, `xgboost`=0.0864, `forest`=0.3347, `catboost`=0.0456) achieved `2022` RMSLE **`0.431915`** and nested OOF RMSLE **`0.377767`**, verified with `huber_log_stack_top5 - single_gbm` = `-0.003458` (`95% CI [-0.004783, -0.002214]`, `53` week blocks). `huber_log_stack_top5` is also persisted at `models/nyc/phase08/lowest_v22_ensemble.joblib` for traceability, while **`huber_log_stack_top5`** is selected cleanly under `near_tie_rmsle = 0.001` and operational simplicity.

---

## 2. Candidate Ensemble Benchmark (`oof_nested` & Frozen `2022`)

| Candidate | Family | Scale | Nested OOF RMSLE | 2022 RMSLE | 2022 MAE (USD) | 2022 RMSE (USD) | 2022 R² | Constituents Size (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `huber_log_stack_top5` | stacking_robust | log | 0.377767 | 0.431915 | $230,510 | $708,705 | 0.6809 | 8.57 |
| `huber_log_stack_all9` | stacking_robust | log | 0.376990 | 0.431981 | $230,879 | $727,089 | 0.6641 | 8.81 |
| `ridge_log_stack_top5` | stacking_linear | log | 0.379029 | 0.432099 | $242,917 | $725,549 | 0.6655 | 8.57 |
| `ridge_log_stack_all9` | stacking_linear | log | 0.378565 | 0.432148 | $244,285 | $748,179 | 0.6443 | 8.81 |
| `simplex_rmsle_dollar_all9` | convex_simplex | dollar | 0.379301 | 0.433520 | $250,504 | $741,139 | 0.6510 | 8.81 |
| `moe_predicted_tier_top5_log` | moe_observable | log | 0.379657 | 0.433659 | $251,143 | $751,101 | 0.6416 | 8.57 |
| `simplex_rmsle_log_top5` | convex_simplex | log | 0.379537 | 0.433697 | $251,235 | $750,565 | 0.6421 | 8.57 |
| `simplex_rmsle_log_all9` | convex_simplex | log | 0.379591 | 0.433699 | $251,257 | $748,262 | 0.6443 | 8.81 |
| `ridge_log_stack_boost4` | stacking_linear | log | 0.380216 | 0.433779 | $245,452 | $736,051 | 0.6558 | 0.53 |
| `huber_log_stack_boost4` | stacking_robust | log | 0.378948 | 0.433961 | $234,197 | $722,437 | 0.6684 | 0.53 |
| `best_triple_oof_log` | subset_search | log | 0.380274 | 0.434997 | $255,628 | $751,791 | 0.6409 | 8.36 |
| `simplex_rmsle_log_boost4` | convex_simplex | log | 0.380517 | 0.435058 | $252,509 | $758,938 | 0.6340 | 0.53 |
| `single_gbm` | single | dollar | 0.381265 | 0.435374 | $247,240 | $752,077 | 0.6406 | 0.15 |
| `pair_catboost_gbm_log` | diverse_pair | log | 0.381622 | 0.436226 | $254,665 | $766,465 | 0.6267 | 0.25 |
| `equal_top5_tree_log` | tree_equal | log | 0.381190 | 0.436265 | $259,142 | $765,644 | 0.6275 | 8.57 |
| `equal_boost4_log` | boosting_equal | log | 0.381992 | 0.437118 | $259,470 | $771,444 | 0.6219 | 0.53 |
| `hgbr_log_stack_all9` | stacking_nonlinear | log | 0.389030 | 0.438652 | $267,173 | $934,025 | 0.4457 | 8.81 |
| `all9_median` | robust_aggregate | dollar | 0.385494 | 0.439998 | $267,829 | $774,480 | 0.6189 | 8.81 |
| `ridge_dollar_stack_all9` | stacking_linear | dollar_millions | 0.416185 | 0.440270 | $238,715 | $677,749 | 0.7081 | 8.81 |
| `pair_catboost_xgboost_log` | diverse_pair | log | 0.385649 | 0.440547 | $266,252 | $775,210 | 0.6182 | 0.27 |
| `single_forest` | single | dollar | 0.387058 | 0.441242 | $265,644 | $753,317 | 0.6394 | 8.05 |
| `single_xgboost` | single | dollar | 0.386558 | 0.442009 | $268,060 | $769,206 | 0.6241 | 0.16 |
| `single_lightgbm` | single | dollar | 0.387421 | 0.442065 | $269,770 | $794,785 | 0.5986 | 0.11 |
| `single_catboost` | single | dollar | 0.389038 | 0.442772 | $269,699 | $788,241 | 0.6052 | 0.10 |
| `pair_catboost_ridge_log` | diverse_pair | log | 0.393252 | 0.447381 | $274,385 | $746,893 | 0.6456 | 0.11 |
| `nnls_dollar_all9` | stacking_linear | dollar | 0.400321 | 0.451484 | $240,107 | $683,794 | 0.7029 | 8.81 |
| `baseline_comparables` | phase06_baseline | dollar | 0.417288 | 0.462150 | $278,014 | $783,724 | 0.6097 | 0.00 |

*Full candidate table (`76` rows): [`reports/ensemble_candidates.csv`](ensemble_candidates.csv). Fitted per-fold & pooled weights: [`reports/ensemble_weights.csv`](ensemble_weights.csv).*

---

## 3. Exhaustive 511-Subset Search & Dollar vs. Log Space Combining

Enumerating all `2^9 - 1 = 511` nonempty equal-weight subsets (`1,022` total scale combinations in [`reports/phase08/subset_search_511.csv`](phase08/subset_search_511.csv)):

- **Best equal subset selected strictly on OOF (`log1p` scale)**: `forest+gbm` (`size = 2`) with pooled OOF RMSLE **`0.391505`** and 2022 RMSLE **`0.433681`** (`RMSE $746,045`).
- **Best equal subset selected strictly on OOF (`dollar` scale)**: `forest+gbm` (`size = 2`) with pooled OOF RMSLE **`0.391217`** and 2022 RMSLE **`0.433306`** (`RMSE $743,216`).
- **Why `log1p` combining vs arithmetic USD matters**: On constrained simplex weights optimizing RMSLE over all 9 models (`simplex_rmsle_log_all9` vs `simplex_rmsle_dollar_all9`), both yield nearly identical RMSLE (`0.433699` vs `0.433520`), whereas equal averaging that includes `ridge`/`pca_ridge` in arithmetic USD space transmits Ridge's `$87.4M` capped outlier heavily into RMSE, while `log1p` averaging suppresses multiplicative outlier leverage naturally without output clipping.

---

## 4. Residual Correlation & Bias-Variance Decomposition

- **Residual Correlation (`9 × 9` OOF log-error, [`residual_correlation.png`](phase08/residual_correlation.png))**:
  - Tree boosting families share high but incomplete error correlation (`xgboost` vs `lightgbm` `r = 0.9844`, `gbm` vs `xgboost` `r = 0.9738`), while architecturally distinct learners exhibit lower residual correlation with `gbm` (`gbm` vs `ridge` `r = 0.9195`, `gbm` vs `adaboost` `r = 0.9065`).
  - Low residual correlation alone does **not** make a weak model useful in equal blends (`all9_median`, `pair_catboost_ridge`), because linear/shallow learners have much higher individual variance (`ridge` 2022 RMSLE `0.466622`, `adaboost` `0.513866`) that overwhelms the covariance benefit unless downweighted by constrained simplex optimization.
- **Exact Variance-Covariance Gain ([`bias_variance_decomposition.csv`](phase08/bias_variance_decomposition.csv))**:
  - For convex top-5 `simplex_rmsle_log_top5` on frozen 2022 (log1p-linear decomposition), MSLE is `0.188093` = `bias²=0.001845` + `blend_var=0.186249`; cross-model diversity reduces error variance from weighted individual variance `0.189496` down to `0.186249` (`-0.003248` variance gain). Affine log stacking (`huber_log_stack_top5`) lowers frozen 2022 MSLE further to `0.186551` via slope-sum `1.0191` and intercept `-0.1950`.

---

## 5. Stacking & Observable-Only Mixture of Experts (MoE)

- **Stacking Overfitting Guard (`nested_oof` vs `independent_2022`)**:
  - Comparing linear regularized stacking (`ridge_log_stack_all9`, `ridge_dollar_stack_all9`, `nnls_dollar_all9`) and bounded nonlinear stacking (`hgbr_log_stack_all9`) on strictly held-out nested OOF folds (`2..5`): note whether adding an unconstrained log intercept or nonlinear depth-2 trees shifts 2022 dollar bias / RMSLE cleanly without overfitting noisy OOF residuals.
- **Observable Mixture-of-Experts (`predicted_tier`, `borough_name`, `property_type`; never true sale prices)**:
- `huber_log_stack_top5`: nested OOF `0.377767`, frozen 2022 `0.431915`
- `moe_borough_name_all9_log`: nested OOF `0.379825`, frozen 2022 `0.433525`
- `moe_borough_name_top5_log`: nested OOF `0.379613`, frozen 2022 `0.433550`
- `moe_predicted_tier_top5_log`: nested OOF `0.379657`, frozen 2022 `0.433659`
- `moe_predicted_tier_all9_log`: nested OOF `0.379842`, frozen 2022 `0.433663`
- `simplex_rmsle_log_top5`: nested OOF `0.379537`, frozen 2022 `0.433697`
- `simplex_rmsle_log_all9`: nested OOF `0.379591`, frozen 2022 `0.433699`
- `moe_property_type_top5_log`: nested OOF `0.379636`, frozen 2022 `0.433731`
- `moe_property_type_all9_log`: nested OOF `0.379864`, frozen 2022 `0.433734`
- `single_gbm`: nested OOF `0.381265`, frozen 2022 `0.435374`
  - Weight trajectories per predicted price tier (`T1..T4` derived from OOF `gbm` predictions only) are logged in [`moe_diagnostics.csv`](phase08/moe_diagnostics.csv) and [`ensemble_weights.csv`](ensemble_weights.csv).

---

## 6. Model Disagreement Spread (Uncalibrated Uncertainty Indicator)

Across top boosting learners (`boost4`), Spearman correlation between cross-model `log1p` prediction standard deviation and realized `|log_error|` on frozen 2022 is **`r = 0.1571`**:

- `low_spread` (`n=7465`, mean log std `0.0225`): 2022 RMSLE `0.36851`, MdAPE `13.84%`, MAE `$162,571`
- `mid_spread` (`n=7464`, mean log std `0.0417`): 2022 RMSLE `0.43195`, MdAPE `16.11%`, MAE `$208,015`
- `high_spread` (`n=7464`, mean log std `0.0773`): 2022 RMSLE `0.50085`, MdAPE `18.88%`, MAE `$407,838`

*Caution: Inter-model spread tracks relative prediction difficulty across properties, **not** calibrated prediction intervals or quantile coverage; formal temporal conformal/interval calibration belongs strictly to Phase 09.*

---

## 7. Operational Cost & End-to-End Parity

- **Accuracy vs Complexity Frontier**: [`efficiency_tradeoff.png`](phase08/efficiency_tradeoff.png) compares RMSLE against base training time and artifact size (`forest` alone is `8.05 MB` vs `< 0.5 MB` combined for `gbm + xgboost + lightgbm + catboost`).
- **Verified Raw End-to-End 2022 Execution**: Loading `huber_log_stack_top5` from [`selected_ensemble.joblib`](../models/nyc/phase08/selected_ensemble.joblib) and running raw predictions across all `n = 22,393` frozen 2022 development feature rows completed in **`1.246s`** (peak RSS `2.27 GiB`), reproducing cached predictions with `max |diff| = 6.33e-08` USD.
