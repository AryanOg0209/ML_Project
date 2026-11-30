# Phase 07 Common-Input Model Benchmark & Diagnostic Selection Report

## 1. Benchmark Setup & Integrity

All nine prescribed model families were benchmarked strictly on the frozen Phase 05 common-input preprocessing contract (`train`-only Box-Cox target transformation, fold-median numeric imputation, missingness flags, and sparse-compatible one-hot categorical encoding; zero Phase 06 target/comparable leakage) under the Phase 04 chronological unseen-parcel evaluation protocol:

- **Pooled 5-fold expanding out-of-fold validation (`oof`, `n = 34,201`)**: Base predictors were re-estimated per fold (`1` through `5`) over expanding 2019–2021 history with unseen parcels only.
- **Frozen independent development holdout (`independent_2022`, `n = 22,393`)**: Tuned hyperparameters selected strictly on pooled OOF RMSLE were refit on all 2019–2021 training rows (`50,906` rows, `172` encoded features) and evaluated once on frozen 2022 transactions.
- **Sealed partitions**: `2023` calibration (`17,377`) and `2024` final-test (`10,373`) labels remained completely unopened (`protected_targets_opened = false`).
- **Search completion**: All `675 / 675` temporal tuning trials (`9` models × `15` trials × `5` folds; `135` per fold) finished with `0` failures, `5,156.47s` CPU sum (`2,034.16s` wall), peak worker RSS `1.96 GB`, and verified prediction/model hashes in [`reports/phase07/verification.json`](phase07/verification.json) and [`reports/phase07/model_registry.json`](phase07/model_registry.json).

---

## 2. Primary Benchmark Results (Nine Models vs. Phase 06 Baselines)

Models are ranked by primary metric `RMSLE` (per [`metrics_definition.md`](metrics_definition.md)) across pooled OOF and independent 2022 validation:

| Rank (OOF) | Model / Baseline | OOF RMSLE (`n=34,201`) | OOF MAE (USD) | OOF RMSE (USD) | OOF MdAPE | OOF R² | 2022 RMSLE (`n=22,393`) | 2022 MAE (USD) | 2022 RMSE (USD) | 2022 MdAPE | 2022 R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **`gbm`** (selected single leader) | **0.393850** | **$213,683** | $965,884 | **11.93%** | 0.4753 | **0.435374** | **$247,240** | **$752,077** | **14.02%** | **0.6406** |
| 2 | `xgboost` | 0.396991 | $228,877 | $976,486 | 14.48% | 0.4638 | 0.442009 | $268,060 | $769,206 | 17.04% | 0.6241 |
| 3 | `lightgbm` | 0.397890 | $231,954 | $982,858 | 14.74% | 0.4567 | 0.442065 | $269,770 | $794,785 | 17.15% | 0.5986 |
| 4 | `forest` | 0.399038 | $225,985 | **$965,426** | 14.04% | **0.4758** | 0.441242 | $265,644 | $753,317 | 16.91% | 0.6394 |
| 5 | `catboost` | 0.399134 | $233,252 | $981,436 | 14.87% | 0.4583 | 0.442772 | $269,699 | $788,241 | 17.05% | 0.6052 |
| 6 | `ridge` | 0.422466 | $261,087 | $1,038,504 | 16.87% | 0.3935 | 0.466622 | $301,188 | $964,858 | 18.69% | 0.4085 |
| — | `full_ridge` *(Phase 06 baseline)* | 0.422497 | $261,353 | $1,048,558 | 16.83% | 0.3817 | 0.472392 | $6,112,579 | $870,210,378 | 18.70% | -481,145 |
| 7 | `pca_ridge` (`variance=0.99`) | 0.428895 | $266,477 | $1,042,667 | 17.18% | 0.3886 | 0.471839 | $305,357 | $978,777 | 19.14% | 0.3913 |
| — | `comparables` *(Phase 06 baseline)* | 0.430243 | $248,157 | $987,154 | 15.46% | 0.4520 | 0.462150 | $278,014 | $783,724 | 16.80% | 0.6097 |
| 8 | `tree` | 0.431611 | $268,611 | $1,038,142 | 17.00% | 0.3939 | 0.468813 | $303,063 | $885,333 | 19.10% | 0.5020 |
| — | `local_median` *(Phase 06 baseline)* | 0.442885 | $268,039 | $1,038,445 | 16.36% | 0.3936 | 0.477963 | $304,036 | $882,427 | 17.79% | 0.5053 |
| 9 | `adaboost` | 0.471376 | $318,659 | $1,064,473 | 23.20% | 0.3628 | 0.513866 | $366,349 | $894,408 | 25.99% | 0.4917 |

*Full benchmark table including `global_mean`, `global_median`, and `core_ols`: [`reports/cv_benchmark.csv`](cv_benchmark.csv).*

### Key Comparisons & Statistical Uncertainty (`1,000` calendar-week block bootstrap CIs)

`gbm` (`loss='absolute_error'`, `n_estimators=95`, `max_depth=5`, `learning_rate=0.14`, `subsample=0.85`, `min_samples_leaf=8`) leads every individual Phase 07 model and every Phase 06 baseline on **both** pooled OOF and independent 2022 validation, with zero confidence intervals crossing `0` (`79` OOF week blocks, `53` 2022 week blocks; [`paired_comparisons.csv`](phase07/paired_comparisons.csv)):

- **OOF (`n = 34,201`)**: `gbm - xgboost = -0.003141` (`95% CI [-0.005261, -0.000895]`), `gbm - lightgbm = -0.004040` (`[-0.005748, -0.002195]`), `forest - gbm = +0.005188` (`[0.003380, 0.006835]`), `catboost - gbm = +0.005284` (`[0.003610, 0.006896]`), `comparables - gbm = +0.036393` (`[0.033709, 0.038871]`).
- **Frozen 2022 (`n = 22,393`)**: `gbm - xgboost = -0.006635` (`[-0.008579, -0.004590]`), `gbm - lightgbm = -0.006691` (`[-0.008252, -0.005124]`), `forest - gbm = +0.005868` (`[0.003588, 0.008014]`), `catboost - gbm = +0.007399` (`[0.005081, 0.009574]`), `comparables - gbm = +0.026776` (`[0.024024, 0.029409]`).
- Notably, on frozen 2022 the spatial-temporal `comparables` baseline (`0.462150` RMSLE, `$783,724` RMSE) beat linear `ridge` (`0.466622`), `tree` (`0.468813`), `pca_ridge` (`0.471839`), and `adaboost` (`0.513866`), whereas all five top nonlinear ensemble/boosting trees (`gbm`, `forest`, `xgboost`, `lightgbm`, `catboost`) substantially outperformed `comparables`.

---

## 3. PCA Comparison (`REQ-MOD-01`)

PCA projection (`StandardScaler` + training-only PCA at retained variance thresholds `0.90`, `0.95`, `0.99`, vs. `off`) degraded pooled OOF accuracy across **all** tested model families (`60` assessments in [`pca_sweep.csv`](pca_sweep.csv), [`pca_pooled.csv`](phase07/pca_pooled.csv), [`pca_scree.png`](phase07/pca_scree.png)):

- **Variance spectrum**: Component 1 accounts for `23.19%–23.30%` across folds `1–5`; `90%` variance requires `33–34` components, `95%` requires `48–49`, and `99%` requires `76–78` out of `148–169` features.
- **`ridge`**: `off = 0.422466` -> `0.99 = 0.428902` -> `0.95 = 0.431792` -> `0.90 = 0.436805`.
- **`lightgbm`**: `off = 0.397890` -> `0.99 = 0.417791` -> `0.95 = 0.417404` -> `0.90 = 0.418816`.
- **`tree`**: `off = 0.431611` -> `0.99 = 0.467543` -> `0.95 = 0.465892` -> `0.90 = 0.465558`.

Mixing normalized geographic coordinates, PLUTO physical measurements, and sparse borough/building indicators into orthogonal linear combinations dilutes sparse axis-aligned thresholds and sharp price-level predictors without improving linear conditioning. Training without PCA (`pca = off`) is retained as the primary common-input specification, while `pca_ridge` (`variance = 0.99`, `0.428895` OOF / `0.471839` 2022) remains in the 9-model benchmark for completeness.

---

## 4. Search Budget, Generalization Gap, Seed Stability & Sensitivities

- **Search budget curve (`5` vs `10` vs `15` trials, [`search_budget_curve.csv`](phase07/search_budget_curve.csv))**:
  - `gbm` improved noticeably at 15 trials (`0.400978` at 5 & 10 -> `0.393850` at 15) when `loss='absolute_error'` entered the search; `xgboost` (`0.400627 -> 0.398190 -> 0.396991`), `catboost` (`0.405242 -> 0.402888 -> 0.399134`), `forest` (`0.399193 -> 0.399193 -> 0.399038`), and `adaboost` (`0.483665 -> 0.471376 -> 0.471376`) stabilized by trial 15; `lightgbm`, `ridge`, and `tree` plateaued within the first 5 trials.
- **Train-to-validation gap ([`train_validation_gap.csv`](phase07/train_validation_gap.csv))**:
  - Across folds `1–5`, `forest` exhibited the largest optimism (`mean train_rmsle = 0.272214` vs `mean fold rmsle = 0.395208`, gap `+0.122994`), followed by `xgboost` (`+0.020701`), `tree` (`+0.008130`), `adaboost` (`+0.004029`), and `lightgbm` (`+0.001632`). By contrast, regularized `catboost` (`-0.004179`), `gbm` (`-0.023481`), `ridge` (`-0.025684`), and `pca_ridge` (`-0.028267`) generalized slightly better on 2020–2021 validation folds than on pooled 2019+ training folds (reflecting noisier early-2019 records).
- **Seed stability (`seeds = 7, 42, 123`, [`seed_pooled.csv`](phase07/seed_pooled.csv))**:
  - All rankings were highly stable: `gbm` ranked `#1` across all 3 seeds (`0.394373`, `0.393850`, `0.394318`), `xgboost` ranked `#2` (`0.396678`, `0.396991`, `0.397353`), `lightgbm` ranked `#3` identically (`0.397890`), and `forest`/`catboost` alternated between `#4` and `#5` within `0.0009` RMSLE.
- **Alternative validations ([`validation_summary.csv`](phase07/validation_summary.csv))**:
  - Non-temporal `random` (`0.396571–0.407241` LightGBM) and `random_price_stratified` (`0.399282–0.412029`) splits look artificially easier than frozen 2022 (`0.442065`) because they interleave calendar periods; `future_unseen_borough` confirms steep cross-borough transfer penalties (`0.894287` LightGBM in held-out Manhattan, `0.739717` in Brooklyn); removing 2019 (`exclude_2019`, [`training_2019_paired.csv`](phase07/training_2019_paired.csv)) changes LightGBM 2022 RMSLE by only `+0.000160` (`[-0.000669, +0.000986]`) and Ridge by `-0.000390`.
- **Pipeline sensitivities ([`sensitivity_pooled.csv`](phase07/sensitivity_pooled.csv))**:
  - `gbm` with `loss='huber'` reached `0.393093` pooled OOF RMSLE and `$939,869` RMSE (`$213,749` MAE, `237.9s`) vs selected `loss='absolute_error'` (`0.393850` RMSLE, `$965,884` RMSE, `$213,683` MAE, `266.4s`) and `loss='squared_error'` (`0.400159` RMSLE).
  - Engineered domain interactions improved `ridge` slightly (`0.422227` vs `0.422466`, RMSE `$1,024,617` vs `$1,038,504`) and were nearly neutral for `lightgbm` (`0.397955` vs `0.397890`).
  - CatBoost native categoricals (`0.400375`, `42.69s`) trailed common one-hot encoding (`0.399134`, `28.65s`).

---

## 5. Numerical Instability Investigation & Root-Cause Resolution

Phase 06 exposed severe Box-Cox inverse extrapolation instability (`full_ridge` uncapped 2022 RMSE `$870.2M`, MAE `$6.11M`, `R² = -481,145`), and Phase 07's benchmark enforced a training-maximum output cap. Rather than treating clipping as sufficient, [`src/phase07_instability.py`](../src/phase07_instability.py) audited every model's prediction tail and Box-Cox pre-image ([`numerical_instability.csv`](phase07/numerical_instability.csv), [`instability_mitigations.csv`](phase07/instability_mitigations.csv)):

1. **Prevalence across models**: Across all 9 models (`34,201` OOF + `22,393` 2022 rows), **zero** tree or boosting models (`tree`, `forest`, `adaboost`, `gbm`, `xgboost`, `lightgbm`, `catboost`) ever hit the Box-Cox upper cap (`at_train_max_cap = 0`, `at_lower_floor = 0`); their maximum 2022 prediction was `$24.22M` (`forest`). Only linear `ridge` (OOF fold 1 cap `$62.0M`; 2022 cap `$87.4M`) and `pca_ridge` (2022 cap `$87.4M`) hit the cap.
2. **Exact mathematical root cause**: On 2022 Queens Q4 transaction `a76deff757ac29d42779cf8e023e6b3c44bdcf4e4b73ae86d61e2ef0f8e2c2d5` (actual price `$975,000`), raw PLUTO `lotfront = 9170.17` exceeds the 2019–2021 training maximum `472.08` (`p99 = 100.0`). Standardized linearly without input bounds, `lotfront` maps to `+556.186` SDs (`coef = +0.0544`), adding `+30.2569` in Box-Cox space (`raw_bc = 49.3105`). With `lambda = 0.047027`, the Box-Cox inverse `(1 + lambda * z)^(1 / lambda)` raises that excess to the `21.26`th power, amplifying the linear error to **`$119,857,119,232`** uncapped (`$75.13B` in standalone LSQR refit, `$73.26B` in `pca_ridge`). Even Phase 07's `$87.4M` output cap left `ridge` and `pca_ridge` predicting `$87.4M` on a `$975k` property, pulling 2022 `ridge` `R²` down to `0.4085` (and Q4 segment `R²` to `-263.38`).
3. **Training-only pre-prediction covariate bounding**: Clamping continuous inputs strictly to `[train_min, train_max]` *before* the linear model computes its Box-Cox prediction (with **no** output price cap) completely eliminated `>$100M` blowups: 2022 `ridge` maximum prediction dropped from `$75.13B` to `$57.19M` (`over_100m_count = 0`), `RMSE` dropped from `$502.07M` uncapped / `$964,858` capped to **`$773,378`**, `R²` jumped from `0.4085` to **`0.6200`**, and `RMSLE` improved from `0.466622` to **`0.465739`** (`[p0.1, p99.9]` input clamping improved 2022 RMSLE further to `0.465222`, and `log1p` reached `0.465404` RMSLE / `$773,230` RMSE). Because tree splits threshold covariates inherently (`lotfront <= threshold`), tree-based learners are structurally immune to extreme continuous outliers.

---

## 6. Heterogeneity Across Price Tiers & Motivation for Phase 08

Segment error diagnostics ([`segment_errors.csv`](phase07/segment_errors.csv)) reveal strong regime specialization across models, directly motivating Phase 08 ensemble combinations and observable Mixture-of-Experts diagnostics:

- **Q5 (top price tier, `n=7,101` OOF / `6,190` 2022)**: `gbm` dominates decisively (`0.35102` OOF RMSLE / `0.34337` 2022 RMSLE vs next-best `0.378–0.380`), explaining much of its aggregate margin.
- **Q1 (lowest price tier, `n=5,742` OOF / `2,602` 2022)**: `gbm` (`loss='absolute_error'`) drops to **rank 9 on OOF (`0.81374`) and rank 8 on 2022 (`1.07944`)**, whereas `adaboost` (`0.74071` OOF / `0.97485` 2022), `xgboost` (`0.78225` OOF / `1.04815` 2022), and `forest` (`0.78669` OOF / `1.04160` 2022) perform substantially better.

---

## 7. Selection Outcome & Limitations for Phase 08

- **Phase 07 single-model winner**: **`gbm`** (`0287fb804d7ca304_gbm.joblib`, trial 11) is the undisputed single-model benchmark leader on OOF (`0.393850`), independent 2022 (`0.435374`), and 2022 dollar accuracy (`$247,240` MAE, `$752,077` RMSE, `R² = 0.6406`), despite slower fit time (`73.05s` full fit vs `1.31s` XGBoost / `0.71s` LightGBM).
- **Retained for Phase 08**: All nine registered candidate models and their verified OOF (`34,201 × 9`) and 2022 (`22,393 × 9`) prediction matrices are carried forward unchanged.
- **Remaining caveats**: (1) All nine models systematically underpredict median 2022 prices (`-6.3%` to `-18.5%` dollar bias; `gbm` underprediction rate `67.3%`) due to 2021–2022 market appreciation not yet calibrated in Stage 1 point forecasts (calibration is deferred to Phase 09); (2) `forest` exhibits a `+0.123` train-validation RMSLE gap (`8.44 MB` artifact); (3) unclipped linear models on raw PLUTO covariates remain sensitive to anomalous lot measurements unless input-bounded or downweighted in log-space ensembles.
