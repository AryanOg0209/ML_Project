# Phase 09 Analysis E — Error Breakdown, Outlier Provenance, Temporal Shift & Stacker Stability

**Partition Scope:** Exclusively development partitions (`2019–2021` OOF `n = 34,201`; nested `n = 24,608`; frozen `2022` val `n = 22,393`; `protected_targets_opened = false`). Every public row identifier is anonymized (`property_hash`, zero street addresses or unmasked BBLs).

## 1. Granular Segment & Extreme Tail Breakdown (`2022` Holdout)

From [`segment_errors.csv`](../segment_errors.csv) (`758` rows across 11 architectures & 9 slices):

- **Typical Mid-Market Performance (`mid_80pct`, `n = 17,867`, 80% of NYC market):** `huber_log_stack_top5` reaches **`0.1934` RMSLE**, **`10.59%` MdAPE**, and **`$130.1k` MAE** (vs `single_gbm`: `0.2053`, `12.20%`, `$141.0k`; `baseline_comparables`: `0.2380`, `14.06%`, `$162.7k`).
- **Extreme Tails (`price_tail_percentile` & `price_tier_fixed`):**
  - **`bottom_1pct` (`n = 224`):** All models suffer massive `3.04–3.10` RMSLE (`1,481%–1,537%` MdAPE, `+$680k–$715k` median overprediction bias). Inspection of `worst_abs_log` in [`hardest_houses.csv`](../hardest_houses.csv) confirms these are structurally normal `1,600–3,600 ft²` Brooklyn/Manhattan properties trading at `$10,000–$20,000` (unrecorded nominal/related-party/partial transfers, as NYC DOF does not expose verified distress flags).
  - **`luxury_2m_plus` (`n = 1,346`, `$2M+`):** `huber_log_stack_top5` significantly reduces luxury RMSLE (`0.4732`, MAE `$1.278M` vs `single_gbm` `0.5255`, `$1.412M`), yet exhibits `-$665.5k` median underprediction bias driven by tree mean reversion and sparse Manhattan townhouse comparables (`$20M–$56M` sales in `hardest_houses.csv`).
- **Geography & Structural Eras:**
  - **Boroughs:** Best accuracy in Staten Island (`0.2997` RMSLE, `11.31%` MdAPE) and Bronx (`0.3875`, `11.71%`); worst in Manhattan (`n = 243`, `0.6696` RMSLE, `27.10%` MdAPE) and Brooklyn (`0.5319`, `14.78%`).
  - **Construction Era & Missingness:** Pre-1920 historic stock (`0.5634` RMSLE, `n = 3,775`) shows +0.2165 higher RMSLE than `1980–1999` (`0.3469`, `n = 1,679`), reflecting unrecorded interior gut renovations. Missing covariates (`1_to_3_missing`, `n = 1,381`) elevate `huber_log_stack_top5` RMSLE from `0.4279` (`0_missing`) to `0.4893`.

## 2. Provenance of `lotfront = 9170.17` & Box-Cox Extrapolation Safeguards

Cross-archive inspection across all local NYC DCP historical PLUTO releases (`18V1`–`24v4`), `pluto_change_file.csv`, and `pluto_latest.csv` (`26v3`) established the exact origin of `transaction_id = a76deff757ac29d42779cf8e023e6b3c44bdcf4e4b73ae86d61e2ef0f8e2c2d5` (`2022-03-25`, Queens two-family `B1`, `actual = $975,000`):

1. **Upstream Multi-Year PLUTO Source Typo:** Every historical PLUTO archive from `18V1` (`nyc_pluto_18v1.zip`) continuously through `24v4` recorded **`lotfront = 9170.17` ft** against `lotarea = 3,214 ft²`, `lotdepth = 118.58 ft`, `bldgarea = 2,024 ft²` (contradicting rectangular lot area by **`338.3×`**). The upstream DCP typo was absent from `pluto_change_file.csv` and only corrected years later to **`63.0` ft** in `pluto_latest.csv` (`26v3`).
2. **ETL Point-in-Time Fidelity vs. Cleaning Gap:** Historical snapshot matching (`21v2` matched prior to March 2022) accurately preserved `9170.17` rather than leaking `2026` knowledge. However, `src/phase03_clean.py:82-85` only masked `lotfront <= 0`, allowing **24** dev rows with `lotfront*lotdepth/lotarea > 5` (including **22** in `2022`) to enter linear Box-Cox pipelines unflagged.
3. **Safeguard Comparison ([`outlier_lotfront_audit.csv`](outlier_lotfront_audit.csv)):**
   - **Uncapped Box-Cox Ridge:** Explodes on row `a76deff...` to **`$75,132,048,275`** (`$75.13B`, `2022 R² = -160,159.8`, bad-geometry `RMSLE = 2.4146`).
   - **Phase 07 Output Ceiling Only (`$87.4M`):** Masks catastrophic overflow (`R² = 0.4081`) yet row `a76deff...` STILL predicts **`$87,400,000`** (`89.6×` actual!), leaving bad-geometry `MAE = $4.136M` (`RMSLE = 0.9969`).
   - **Training `[min, max]` Clipping (`472.08` max):** Fails to catch internal geometric absurdities — clamping `9170.17 -> 472.08` still overpredicts row `a76deff...` at **`$1,657,218`** (`+70%`) because `472 ft` frontage on a `3,214 ft²` lot remains `17.4×` area-inconsistent!
   - **Percentile `[p0.1, p99.9]` Clipping & Geometry Ratio Masking (`>5x or <0.2x` -> `NaN`):** Stabilize row `a76deff...` cleanly (`$945,450` and `$793,600`), cutting bad-geometry `MAE` from `$4.14M` to `$217.4k`/`$229.4k`.
   - **Tree & Stacker Structural Immunity:** `single_gbm` (`$832,974` raw vs `$832,974` at `63.0 ft` and `$821,149` masked) and `huber_log_stack_top5` (`$827,960` raw vs `$821,323` at `63.0 ft` vs `$815,605` masked; `<0.8%` shift) ignore the typo via axis-aligned split thresholds, though any downstream linear stacker or ceiling cap remains sensitive to covariate/inflation boundary extrapolation.

## 3. Verified `with_2019` vs. `without_2019` & Temporal Drift

Cross-checking Phase 07 (`lightgbm` paired `with - without 2019` RMSLE reproduces bit-for-bit **`+0.0001596`**) and extending across all core models + full 2019-free `huber_log_stack_top5` refit ([`temporal_shift_2019_2022.csv`](temporal_shift_2019_2022.csv), [`temporal_2019_paired_extended.csv`](temporal_2019_paired_extended.csv)):

- **Covariate & Target Shift ([`covariate_drift_psi.csv`](covariate_drift_psi.csv)):** Between `2019` and `2022`, `sale_price` (`PSI = 0.2581`, median `$680k -> $850k`, `KS = 0.2119`) and `tract_median_gross_rent` (`PSI = 0.3354`, median `$1,407 -> $1,567`) shift severely, whereas `2020–2021 -> 2022` `PSI` drops sharply (`0.0751` price, `0.0341` gross rent) and physical lot/building size stays stationary (`PSI <= 0.0103`).
- **Model-Specific Effect (`with_2019 - without_2019` 2022 RMSLE):**
  - Individual boosters show slight or negligible gains from dropping 2019 (`xgboost +0.00068`, `lightgbm +0.00016` / `RMSE +$15.7k`, `catboost +0.00010`), whereas `ridge` (`-0.00031`, CI `[-0.00055, -0.00009]`) benefits from 2019 sample size (`50,906` vs `41,391`).
  - Crucially, **`huber_log_stack_top5` performs significantly BETTER WITH 2019 (`with - without = -0.003294`, 95% CI `[-0.004237, -0.002462]`, `0.4319` vs `0.4352`)**: dropping 2019 removes Fold 1 (`9,593` OOF predictions), halving the out-of-fold history available to fit the 5-model `HuberRegressor` stacker.

## 4. Phase 08 Coefficient Stability (`lightgbm = -0.0110`) & Provisional Stacker vs. `single_gbm`

1. **Collinearity Origin of Negative LightGBM Coefficient ([`ensemble_constituent_corr.csv`](ensemble_constituent_corr.csv), [`ensemble_constituent_vif.csv`](ensemble_constituent_vif.csv), [`ensemble_stability.csv`](ensemble_stability.csv)):**
   - All five `top5` `log1p` OOF predictors are severely collinear (`r = 0.966–0.987`, `r(xgboost, lightgbm) = 0.9871`; **`VIF`: `xgboost = 55.33`, `lightgbm = 53.05`, `catboost = 37.70`, `gbm = 32.33`, `forest = 23.41`**).
   - Across `100` week-block bootstrap resamples, `lightgbm` weight averages **`-0.0101 ± 0.0224`** (`p05 = -0.0438`, `p95 = +0.0205`, crossing zero in **`63%` negative / `37%` positive** resamples), and flips sign across folds (`+0.0515` Fold 1, `-0.0128` Fold 2, `+0.0421` Fold 3, `+0.0433` Fold 4, `-0.0052` Fold 5). By contrast, `gbm` (`0.5609 ± 0.0156`), `forest` (`0.3330 ± 0.0155`), `xgboost` (`0.0833 ± 0.0274`), and `catboost` (`0.0506 ± 0.0188`) remain strictly positive across **100%** of bootstraps.
   - Dropping `lightgbm` (`full_oof_huber_top4_no_lgbm`) yields `0.431908` 2022 RMSLE vs `0.431917` (noise-equivalent `-0.000008`), proving `-0.0110` is **multicollinearity variance around zero**, not inverse predictive signal. Constrained nonnegative `simplex_rmsle_log_top5` degrades (`0.433697`) primarily by forcing `intercept = 0.0` rather than eliminating negative weights.
2. **Provisional Ensemble vs. Single Best Learner ([`ensemble_vs_gbm_comparison.csv`](ensemble_vs_gbm_comparison.csv)):**
   - Treating `huber_log_stack_top5` strictly as a **provisional development winner** pending Phase 10/11 verification:

| Candidate | Role Status | 2022 RMSLE | 2022 MAE | 2022 RMSE | 2022 R² | MdAPE | Total Size | Warm Single p50 | Batch 22,393 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `huber_log_stack_top5` | Provisional dev winner (`5` models) | **`0.431915`** | **`$230,510`** | **`$708,705`** | **`0.6809`** | **`12.33%`** | `8.61 MB` (`9.03M B`) | `68.92 ms` *(cold `262.5 ms`)* | `1.058s` |
| `single_gbm` | Best single learner (`1` model) | `0.435374` | `$247,240` | `$752,077` | `0.6406` | `14.02%` | **`0.15 MB`** (`156.8K B`) | **`9.97 ms`** | **`0.269s`** |
