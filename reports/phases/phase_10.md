# Phase 10 Verification Report — Analyses C, D & F

## Scope, Environment & Seal Compliance

Consistent with [`IMPLEMENTATION_MASTERPLAN.md`](../../docs/IMPLEMENTATION_MASTERPLAN.md) (§15, gates `T16`–`T18`), Phase 10 executed **Efficiency & Learning Curves (Analysis C)**, **Robustness, Shift & OOD Screening (Analysis D)**, and **Interpretability, Economic Plausibility & Ethics Audit (Analysis F)** strictly on frozen development data (`2019–2021` train `50,906` / 5-fold OOF `34,201`; `2022` validation `22,393` rows; seed `42`; `threadpool_limits(limits=2)` on `Windows 11`, `Intel i7-1360P`, `15.69 GB` RAM, CPU-only). Both `2023` calibration (`17,377` rows) and `2024` final-test (`10,373` rows) labels remained strictly sealed (`protected_targets_opened = false`).

---

## Key Verified Findings

1. **Analysis C — Efficiency, Footprint, Pareto & Learning Curves ([`analysis_c_efficiency.md`](../phase10/analysis_c_efficiency.md), [`efficiency.csv`](../efficiency.csv), [`learning_curve.csv`](../learning_curve.csv)):**
   - **Pareto Frontiers (`13` models measured):** Programmatic dominance identifies three tiers: single `gbm` (`0.43537` RMSLE, `9.34 ms` p50 warm single-row, `0.150 MB` serving), forest-free `huber_log_stack_boost4` (`0.43396` RMSLE, `41.57 ms` p50, **`0.534 MB`** — `-93.8%` disk vs top5), and provisional winner `huber_log_stack_top5` (`0.43192` RMSLE, `68.19 ms` p50, `1.07s` / `22,393` batch, `8.607 MB` full bundle dominated by `forest` `8.046 MB`). `tree` (`8.14 ms`) leads 1-row warm latency, while `ridge` (`0.0057 MB`, `137.9 ms` batch `22,393` = `162k rows/s`) leads size and full-batch throughput. Peak RSS across all scripts stayed `<= 1,800.17 MB`.
   - **Learning Curves & Locality:** Legal training capacity before `2022` caps at `50,906` rows; `100,000` and `200,000` are explicitly marked `N/A_exceeds_legal_train_50906`. `ridge` hits a high-bias plateau by `10k` rows (`0.4685 -> 0.4666` at `50.9k`), whereas `chronological_most_recent` `25%` (`12,726` recent sales) beats full `50,906` stratified history on `lightgbm` (`0.4398` vs `0.4421`), confirming `2019–2021` appreciation drift. Local intra-NYC models strongly improve Manhattan (`-0.019..-0.083` RMSLE), Brooklyn, Queens (fixing pooled `ridge R² = -4.58 -> +0.33`), and Staten Island, while pooled boosters aid Bronx (`-0.004..-0.008`). Zero cross-city generalization claimed.

2. **Analysis D — Perturbation Stress, Geographic Shift & OOD Screening ([`analysis_d_robustness.md`](../phase10/analysis_d_robustness.md), [`robustness.csv`](../robustness.csv), [`ood_validation.csv`](../ood_validation.csv)):**
   - **Noise & Missingness (`85` runs w/ descendant ratio recompute):** `huber_log_stack_top5` degrades least across every MCAR rate (`5/10/20/30%` -> `ΔRMSLE +0.0067..+0.0552`), key-feature drops (`bldgarea +0.0376`, `lat/lon +0.0338`), unseen categories (`+0.0014`), and multiplicative numeric noise (`±5/10/20%` -> `+0.0030..+0.0304`), whereas linear Box-Cox `ridge` explodes to `2.5681` RMSLE (`R² = -182.9`, `$6.49M` MAE) at `±20%` noise.
   - **Geographic Holdout & Heuristic OOD Screen:** Cross-borough transfer fails on unseen Manhattan (`0.848–1.020` RMSLE) and Brooklyn (`0.675–0.768`), confirming strictly intra-NYC support. The heuristic OOD screen flags `4.84%` (`1,083 / 22,393`) of `2022` transactions (`ood_warned_any` MAE `$263.5k` vs `$228.8k`; `flag_impossible_geometry` catches `22` extreme parcels where `ridge` hits `$4.14M` MAE; `flag_range_extrapolation` catches `2` parcels where `ridge` hits `$43.2M` MAE; `flag_unseen_category` hits `24.99%` MdAPE). Heuristic only — formal intervals remain deferred to Phase 11.

3. **Analysis F — Permutation Importance, Exact SHAP, PDP/ICE/ALE & Ethics ([`analysis_f_interpretability.md`](../phase10/analysis_f_interpretability.md), [`interpret_summary.md`](../interpret_summary.md), [`importance.csv`](../importance.csv)):**
   - **Permutation & Multi-Stage Exact SHAP:** Ranked blocks are `size_and_units` (`+0.0927 ΔRMSLE`), `acs_tract_context` (`+0.0758`), and `location_coords` (`+0.0524`), with recomputed `bldgarea` cascade rising from `+0.0487` -> `+0.0629`. Exact SHAP passes `< 1e-4` additivity across all three layers: base `boxcox_target` (`3.55e-15..1.34e-05`), served meta-stacker `log1p_usd` (`3.55e-15`), and end-to-end `PermutationExplainer` on `huber_log_stack_top5` (`8.88e-15`, `n = 120`), reporting strictly additive `log1p(USD)` and multiplicative `exp(phi)` factors.
   - **Economic Plausibility & Audit:** Feasible `[q05, q95]` PDP/ICE/ALE curves with ratio recomputation verify concave positive `bldgarea` response (`+63.2%`), positive `lotarea` (`+11.6%`), non-monotonic `latitude` Manhattan/Queens peak (`$970k` at `40.748`) vs North Bronx decline (`-14.6%` ALE), and PLUTO anomaly saturation (`lotfront = 9170.17` outside top-10 stacker SHAP drivers). One-hot CatBoost (`0.4428`, `4.17s` fit) slightly beats native categoricals (`0.4437`, `12.96s` fit, `0.090s` faster batch scoring). Lower-rent census tracts (`Q1–Q2`) experience higher relative RMSLE (`0.433–0.451` vs `0.410`) and Ridge instability (`Q1 R² = -3.18`); usage restricted strictly to academic/educational benchmarking.

---

## Executed Commands & Verification Gate

Commands run cleanly under `threadpool_limits(limits=2)`:
- `.\.venv\Scripts\python.exe -m src.cli analysis-efficiency --profile full` -> Exit `0` (`13` models benchmarked, peak RSS `1,800.17 MB`).
- `.\.venv\Scripts\python.exe -m src.cli learning-curve --profile full` -> Exit `0` (`50,906` legal max, `100k`/`200k` N/A, `5` boroughs local vs pooled).
- `.\.venv\Scripts\python.exe -m src.cli analysis-robustness --profile full` -> Exit `0` (`85` perturbation runs, `4.84%` 2022 OOD warned).
- `.\.venv\Scripts\python.exe -m src.cli analysis-interpret --profile full` -> Exit `0` (`4,000` permutation rows, `1,000` tree/linear SHAP, `120` e2e SHAP `max_err = 8.88e-15`).
- `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` -> **206 passed, 3 warnings, 15 subtests passed in 16.14s** (`T00`–`T18`, incl. all 4 checks in [`tests/test_phase10.py`](../../tests/test_phase10.py) and `reports/phase10/verification.json` SHA-256 parity).

*Checkpoint Boundary: Phase 10 complete and awaiting explicit authorization before starting Phase 11 (conformal interval calibration, anomalous valuation flagging, and final predictor lock).* `huber_log_stack_top5` remains **provisional development winner** until Phase 11 (`boost4` documented as compact alternative).
