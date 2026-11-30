# Phase 09 Verification Report — Analyses A, B & E

## Alignment & Scope Correction

Consistent with [`IMPLEMENTATION_MASTERPLAN.md`](../../docs/IMPLEMENTATION_MASTERPLAN.md) (§14–§16), Phase 09 executes **Feature Ablation & Selection (Analysis A)**, **Data & Prediction Visualization (Analysis B)**, and **Error Analysis, Provenance & Stability (Analysis E)** strictly on frozen development data (`2019–2021` train/OOF and `2022` validation). Conformal interval calibration and model locking belong to **Phase 11** (`docs/PROJECT_STATE.json`, `DECISIONS.md`, `BLOCKERS.md`, and `AI_HANDOFF.md` updated accordingly). Both `2023` calibration (`17,377` rows) and `2024` final-test (`10,373` rows) labels remained strictly unopened (`protected_targets_opened = false`).

## Key Verified Findings

1. **Analysis A — Feature Ablation & Selection ([`analysis_a_ablation.md`](../phase09/analysis_a_ablation.md), [`ablation_groups.csv`](../ablation_groups.csv), [`feature_selection.csv`](../feature_selection.csv)):**
   - **Dependency Integrity:** Transitive descendant cascading verified programmatically (`size_and_units` removal strips all 3 engineered ratios leaving `47` cols; `structure_and_age` strips `building_area_per_floor` leaving `50` cols). Unmeasured groups (`quality_and_condition`, `macroeconomic`, `amenities_poi`, `neighborhood_price_aggregates`) explicitly documented `N/A`.
   - **Domain Contrast & ACS Drift Finding:** Linear `ridge` depends critically on ACS (`+0.0344` RMSLE loss without it) and fails on raw coordinates (`only_location_coords R² = -0.055`), whereas tree families extract spatial prices from `(latitude, longitude)` and only suffer `+0.043–0.044` when **both** coordinates and ACS are removed (`minus_location_and_acs`). Dropping the high-drift 29 ACS covariates (`tract_median_gross_rent` `2019->2022` `PSI = 0.3354`) improves provisional `huber_log_stack_top5` on both nested OOF (`0.376686` vs `0.377767`) and `2022` (`0.430493` vs `0.431915`, `R² = 0.6991` vs `0.6809`). Engineered ratios (`building_area_per_unit`, `land_area_per_unit`, `building_area_per_floor`) significantly help `gbm` (`+0.00105*`) and `huber_log_stack_top5` (`+0.00066*`).
   - **MI Selection & Re-Tuning:** Train-fold-only MI selection finds `k = 50` matches or slightly beats `k = 59` across trees/linear models (`lightgbm 0.4416`, `catboost 0.4420`), and compact `k = 35` re-tuning confirms Phase 07 hyperparameter recipes were not unfairly tuned only to all 59 columns.

2. **Analysis B — Visualization ([`viz_summary.md`](../viz_summary.md), [`analysis_b_visualization.md`](../phase09/analysis_b_visualization.md), [`viz_manifest.csv`](../phase09/viz_manifest.csv)):**
   - Produced 7 verified PNG figures under [`reports/phase09/figures/`](../phase09/figures/) backed by `temporal_monthly_stats.csv`, `heteroscedasticity_stats.csv`, `segment_errors.csv`, `pca_scree.csv`, `ablation_groups.csv`, and `feature_selection.csv`. Quantified dollar heteroscedasticity (`Spearman r = 0.412`) vs log-space stabilization (`r = 0.122`) and clearly stamped sampled t-SNE (`n = 3,000`) as non-supervised exploratory visualization only.

3. **Analysis E — Errors, Provenance & Stability ([`analysis_e_errors.md`](../phase09/analysis_e_errors.md), [`segment_errors.csv`](../segment_errors.csv), [`hardest_houses.csv`](../hardest_houses.csv)):**
   - **Market Segments:** Mid-80% market sales reach **`0.1934` RMSLE / `10.59%` MdAPE** on provisional `huber_log_stack_top5`, while global `0.4319` RMSLE is dominated by extreme tails (`bottom_1pct` `$10k–$20k` nominal transfers `3.098` RMSLE and `luxury_2m_plus` Manhattan/Brooklyn mansions `-$665.5k` median underprediction).
   - **`lotfront = 9170.17` Root Cause:** Verified across raw historical PLUTO `18V1..24v4` (`9170.17` present upstream; absent from `pluto_change_file.csv`; fixed to `63.0` only in `26v3`). Showed Phase 07 output capping (`$87.4M`) and min/max bounds (`$1.66M`) leave residual geometric distortion, whereas percentile clipping / geometric ratio masking (`>5x or <0.2x`) fully stabilizes Ridge (`$794k–$945k`), and trees remain structurally invariant (`<0.8%` delta).
   - **`with/without 2019` & Coefficient Stability:** Explained `lightgbm`'s `-0.0110` weight via extreme OOF collinearity (`VIF = 53.05`, `r = 0.9871` with `xgboost`; bootstrap `63%` negative, `95% [-0.044, +0.021]`; dropping `lightgbm` changes `2022` RMSLE by `-0.000008`), and showed dropping `2019` helps single boosters mildly while hurting `huber_log_stack_top5` (`+0.0033` RMSLE) due to halving meta-OOF history. Compared provisional `huber_log_stack_top5` (`8.61 MB`, `68.9 ms` warm single-row) vs `single_gbm` (`0.15 MB`, `9.97 ms`).

## Gate & Verification Status

Executed commands cleanly under `threadpool_limits(limits=2)`:
- `.\.venv\Scripts\python.exe -m src.cli analysis-ablation --profile full`
- `.\.venv\Scripts\python.exe -m src.cli analysis-viz --profile full`
- `.\.venv\Scripts\python.exe -m src.cli analysis-errors --profile full`
- `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` -> **202 passed, 3 warnings, 15 subtests passed** (`T00`–`T15`, incl. all 4 tests in [`tests/test_phase09.py`](../../tests/test_phase09.py) with `reports/phase09/verification.json` SHA-256 parity).

*Note: Per Phase 09 authorization scope, `huber_log_stack_top5` remains strictly a **provisional development winner** pending Phase 10 efficiency, robustness, and explainability verification (`C/D/F`).*
