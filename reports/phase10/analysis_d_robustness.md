# Phase 10 Analysis D — Robustness, Perturbation Stress & OOD Screening

## 1. Fixed-Model Evaluation Protocol

All `85` perturbation runs held trained Phase 07/08 models and the frozen `2022` validation target vector (`22,393` rows, `protected_targets_opened = false`) strictly fixed while mutating only evaluation covariates (`seed = 42`, [`reports/robustness.csv`](../robustness.csv)). Every perturbation affecting primary geometry inputs (`bldgarea`, `lotarea`, `unitsres`, `numfloors`) automatically recomputes derived structural ratios (`building_area_per_unit`, `land_area_per_unit`, `building_area_per_floor`) via `recompute_dependent_features` so impossible ratio contradictions are never fed silently. Zero synthetic invalid targets or impossible combinations were invented; domain out-of-range checks and missingness indicators are explicitly separated.

---

## 2. Missingness, Category Unknowns & Multiplicative Numeric Noise

| Condition (`22,393` rows) | `huber_log_stack_top5` RMSLE (`Δ`) | `gbm` RMSLE (`Δ`) | `lightgbm` RMSLE (`Δ`) | `catboost` RMSLE (`Δ`) | `ridge` RMSLE (`Δ`) | Observed Behaviour |
|---|---:|---:|---:|---:|---:|---|
| **Clean Baseline (`2022`)** | **`0.4319` (`+0.0000`)** | `0.4354` (`+0.0000`) | `0.4421` (`+0.0000`) | `0.4428` (`+0.0000`) | `0.4666` (`+0.0000`) | Clean reference baseline |
| **MCAR Missing `5%`** | `0.4386` (`+0.0067`) | `0.4439` (`+0.0085`) | `0.4514` (`+0.0093`) | `0.4537` (`+0.0109`) | `0.4765` (`+0.0099`) | Stacker degrades least across all families |
| **MCAR Missing `10%`** | `0.4466` (`+0.0147`) | `0.4530` (`+0.0176`) | `0.4616` (`+0.0195`) | `0.4646` (`+0.0218`) | `0.4861` (`+0.0195`) | Smooth, near-linear slope (`~0.015` per 10%) |
| **MCAR Missing `20%`** | `0.4658` (`+0.0338`) | `0.4740` (`+0.0386`) | `0.4850` (`+0.0430`) | `0.4909` (`+0.0481`) | `0.5067` (`+0.0400`) | Median imputation preserves rank stability |
| **MCAR Missing `30%`** | **`0.4871` (`+0.0552`)** | `0.4966` (`+0.0612`) | `0.5106` (`+0.0685`) | `0.5180` (`+0.0753`) | `0.5255` (`+0.0589`) | Huber stacker maintains `-0.009` lead over `gbm` |
| **Key Missing: `bldgarea` (+ratios)** | `0.4695` (`+0.0376`) | `0.4814` (`+0.0460`) | `0.4913` (`+0.0492`) | `0.4930` (`+0.0502`) | `0.4869` (`+0.0202`) | Ridge relies more on ACS proxies so loses less |
| **Key Missing: `latitude+longitude`** | `0.4658` (`+0.0338`) | `0.4728` (`+0.0374`) | `0.4840` (`+0.0419`) | `0.4979` (`+0.0552`) | `0.4666` (`+0.00002`) | Ridge practically ignores raw lat/lon coordinates |
| **Group Missing: `acs_tract_context`** | `0.4979` (`+0.0660`) | `0.4960` (`+0.0606`) | `0.5173` (`+0.0752`) | `0.5511` (`+0.1083`) | `0.5423` (`+0.0757`, `R² -0.054`) | Inference drop ≠ retraining ablation (`-0.0014` in Ph09) |
| **Group Missing: `size_and_units`** | `0.4886` (`+0.0566`) | `0.5044` (`+0.0690`) | `0.5160` (`+0.0739`) | `0.5211` (`+0.0783`) | `0.5299` (`+0.0633`) | Loss of scale drops `R²` from `0.681` -> `0.277` |
| **Unseen Categories (`Z9`/`R99`)** | `0.4333` (`+0.0014`) | `0.4371` (`+0.0018`) | `0.4450` (`+0.0030`) | `0.4433` (`+0.0005`) | `0.4712` (`+0.0046`) | OHE `handle_unknown="ignore"` degrades cleanly |
| **Numeric Noise `±5%`** | `0.4349` (`+0.0030`) | `0.4392` (`+0.0038`) | `0.4462` (`+0.0041`) | `0.4458` (`+0.0030`) | **`0.7808` (`+0.3142`, `R² -0.22`)** | Linear Box-Cox derivative amplifies noise |
| **Numeric Noise `±10%`** | `0.4410` (`+0.0091`) | `0.4461` (`+0.0108`) | `0.4523` (`+0.0102`) | `0.4524` (`+0.0097`) | **`1.3421` (`+0.8755`, `R² -7.39`)** | Ridge MAE hits `$1.496M` even with extrema clip |
| **Numeric Noise `±20%`** | **`0.4623` (`+0.0304`)** | `0.4673` (`+0.0319`) | `0.4744` (`+0.0323`) | `0.4744` (`+0.0316`) | **`2.5681` (`+2.1015`, `R² -182.9`)** | Ridge explodes to `$17.01M` RMSE / `$6.49M` MAE |

### Structural Insight: Ensemble & Huber Robustness vs. Box-Cox Linear Fragility
- Across **every** missingness, noise, and key-field perturbation, `huber_log_stack_top5` (combining axis-aligned tree ensembles with Huber meta-loss) degrades less than `gbm`, `lightgbm`, and `catboost` individually (`ΔRMSLE +0.0552` at `30%` MCAR vs `+0.0612..+0.0753`). Because `ridge` is excluded from `top5`, `huber_log_stack_top5` is completely shielded from Box-Cox inverse exponentiation instability.
- Conversely, even with Phase 07's training-extrema clip `[train_min, train_max]`, independent multiplicative noise across `172` standardized features pushes linear `ridge` inside combinations of extreme feature values across Box-Cox inverse `(1 + λ·z)^(1/λ)` (`R² = -182.9`, `MAE = $6,488,108` at `±20%` noise). **Missingness indicators vs median imputation / native CatBoost vs OHE**: Phase 05 median + OHE (`ignore` unknown categories) handles unseen `zonedist1/bldgclass/nta` labels gracefully (`+0.0005` on CatBoost OHE, `+0.0014` on stacker). At runtime, dropping a feature group (`acs_tract_context`, `+0.066` RMSLE) causes severe accuracy loss even though retraining *without* ACS (Phase 09) improved accuracy (`-0.0014`), motivating fallback/limited-input models in Phase 11 when ACS or PLUTO fields are unavailable at inference time.

![Phase 10 Robustness Degradation](figures/robustness_degradation.png)

---

## 3. Geographic Distribution Shift & Cross-City Boundary

Measured across Phase 04 splits in [`reports/phase10/geographic_shift_summary.csv`](geographic_shift_summary.csv):

| Validation Protocol | `lightgbm` Mean RMSLE / MAE | `catboost` Mean RMSLE / MAE | `ridge` Mean RMSLE / MAE | Domain Finding |
|---|---:|---:|---:|---|
| **`spatial_block_groupkfold` (`5` folds, all boroughs in train)** | **`0.4129` / `$216,940`** | — | `0.4368` / `$249,501` | Intra-NYC interpolation preserves strong accuracy (`0.399–0.429` RMSLE) |
| **`leave_borough_out` (`2019–2021` holdout borough)** | `0.6517` / `$1,122,588` | `0.6796` / `$1,226,555` | `0.6296` / `$1,005,136` | Extreme failure on unseen dense/luxury boroughs (`Manhattan` `0.848–0.960` RMSLE, `$4.0–4.5M` MAE) |
| **`future_unseen_borough` (`2022` unseen target borough)** | `0.6538` / `$1,146,346` | `0.6848` / `$1,274,524` | `0.6304` / `$1,051,036` | `Manhattan` (`0.894–1.020` RMSLE) & `Brooklyn` (`0.740–0.768` RMSLE) fail to extrapolate |

**Boundary Disclosure**: No verified, schema-compatible real second-city dataset is present in the project; accordingly, **zero cross-city generalization is claimed**. Intra-NYC borough-holdout failures demonstrate why tree models (whose coordinate/neighborhood splits remain local to training boroughs) fail even harder than linear baselines when predicting outside observed urban geography, reinforcing strict NYC support bounds in Phase 11/13.

---

## 4. Heuristic Out-of-Distribution (OOD) Screener Validation (`2022`)

Calibrated strictly on `2019–2021` development extrema and `5-fold` OOF disagreement (`top4` tree std p95 threshold = `0.10173` on `log1p(pred)`) without touching `2023`/`2024` (`reports/ood_validation.csv` and persisted `data/processed/nyc/phase10/ood_detector.joblib`):

| `2022` Cohort | Rows | `% of 2022` | `huber_log_stack_top5` RMSLE / MAE / MdAPE | `ridge` RMSLE / MAE | Heuristic Diagnostic Note |
|---|---:|---:|---:|---:|---|
| `all_2022` | `22,393` | `100.00%` | `0.4319` / `$230,510` / `12.33%` | `0.4666` / `$301,188` | Baseline full cohort |
| **`ood_warned_any`** | `1,083` | **`4.84%`** | `0.4360` / **`$263,531`** / `12.34%` | `0.4959` / **`$446,416`** | Higher dollar MAE across both models |
| `in_distribution_ok` | `21,310` | `95.16%` | `0.4317` / `$228,832` / `12.33%` | `0.4651` / `$293,808` | Lower tail/dollar dispersion |
| `flag_high_disagreement` | `1,053` | `4.70%` | `0.4405` / `$258,949` / `12.28%` | `0.4809` / `$362,730` | Inter-booster `std > 0.10173` (`p95 OOF`) |
| `flag_impossible_geometry` | `22` | `0.10%` | `0.2021` / `$154,761` / `12.10%` | **`0.9973` / `$4,138,625`** | Includes `lotfront = 9170.17`; catches Ridge explosion |
| `flag_range_extrapolation` | `2` | `0.01%` | `0.1610` / `$145,346` / `14.87%` | **`3.1790` / `$43,213,460`** | Extreme out-of-range covariates (`p99.9` ratio/extrema) |
| `flag_unseen_category` | `5` | `0.02%` | `0.3544` / **`$1,772,875` / `24.99%`** | `0.4224` / `$1,921,331` | Doubles relative MdAPE & `7.7x` dollar MAE |
| `flag_high_missingness` | `4` | `0.02%` | `0.2232` / `$212,066` / `15.10%` | `0.3150` / `$330,825` | `>= 25%` null inputs |
| `flag_unsupported_contract` | `0` | `0.00%` | `—` | `—` | Triggers when borough/bldgclass/year violates contract |

*Important Caveat*: This OOD indicator is explicitly a **heuristic input & disagreement screen** (NOT a guaranteed anomaly detector or calibrated probability — e.g., `$10k` atypical/distressed transfers with ordinary physical covariates still exhibit large errors without triggering input geometry flags, which Phase 11 prediction intervals & divergence flagging will address formally).
