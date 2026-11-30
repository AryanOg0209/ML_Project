# CasaCast AI handoff

## Current state

Use the phase ledger for the current checkpoint and authorization boundary. [Phase ledger](PROJECT_STATE.json) · [Implementation masterplan](IMPLEMENTATION_MASTERPLAN.md) · [Prediction contract](PREDICTION_CONTRACT.md) · [Decisions](DECISIONS.md) · [Blockers](BLOCKERS.md)

Phase 13 completed the NYC application and verified Python, REST, Streamlit and CSV parity. Start at the API setup instructions and browser evidence. Both surfaces use the frozen Phase 11 predictor and interval parameters, and the research interface reads published Phase 12 aggregates. Phase 14 awaits authorization. [Web API](API_CONTRACT.md) · [UI verification](../reports/ui_test_report.md)

Phase 12 evaluated the locked predictor and 18 comparators on 10,373 frozen 2024 transactions. The full predictor measured 0.46605 RMSLE and $263,626 MAE. At an 80% nominal level, coverage was 77.72% for full inputs and 76.63% for limited inputs. The 2024 targets were evaluated once under the frozen protocol. [Final evaluation](../reports/final_evaluation.md) · [Predictor lock](../reports/selection_lock.json) · [Inference contract](INFERENCE_CONTRACT.md)

## Historical Phase 02B handoff

Local checkpoint `e7eecaf` preserves the verified nine-release PLUTO replay. The six-year cohort contains 129,760 historical matches with zero future matches. Of the 128,815 original complete-core records, 107,007 pass the field-specific check and 106,990 also have at least 50 usable candidate values. The audited feature set contains 56 features. [Phase 02B compliance evidence](../reports/phase02b/COMPLIANCE_PREPARATION.md)

The original Ames predictor remains the legacy demo. The NYC project targets sale prices for single-, two- and three-family dwellings. The four frozen roles are 2019–2021 training, 2022 validation, 2023 calibration and 2024 final evaluation. Phase 03, final training and holdout evaluation require instructions from the project owner.

## Why Phase 02B exists

Phase 02 joined historical sales by BBL to contemporary PLUTO 26v3. It exposed 254,418 of 345,121 development transactions to a future snapshot. Treat that dataset and its old metrics as provisional audit material. The current work matches using the latest evidenced release available at the prediction cutoff and leaves unmatched parcels unmatched. The Change File is evidence of specific corrections and cannot reconstruct full historical parcel states.

## Latest verified results

- Nine reviewed releases matched 129,760 of 130,012 preliminary candidates across all four roles. Zero selected snapshots postdated the sale cutoff.
- 128,815 matched rows had the six checked core fields before a freshness policy or Phase 03 cleaning. This is a provisional count.
- Development matched 92,694 of 92,796 candidates. Median 2022 age fell from 1,032 to 215 days. A 365-day cutoff retained 89,476 development rows and remains a diagnostic.
- The final Phase 02B feature audit generated 66 columns and qualified 56. The inference contract covers archived parcel attributes, vintage-compatible ACS tract measures and valuation month. Mortgage rates remain excluded pending complete publication and vintage evidence. [Feature contract](../reports/phase02b/feature_availability_contract.csv)
- Calibration and final features and targets have separate stores. Ordinary NYC loaders accept only train and validation. The restricted historical check reads held-out features and exports aggregate counts. The same OS user can still open legacy files directly.
- The nine-release replay and the subsequent development feature Parquet reproduced byte for byte. [Source replay](../reports/phase02b/REPLAY_VERIFICATION.md) · [Feature rerun hashes](../reports/phase02b/feature_feasibility_replay.json) · [Test log](../reports/phase02b/feature_feasibility_tests.txt)

## Where to resume

1. The nine checksummed ZIPs are in the ignored historical data directory. Use an isolated run directory for replay. Continue investigating a substantiated 2023 refresh and early-2024 coverage before PLUTO 24v2 becomes available. [Archive inventory](../reports/phase02b/verified_historical_manifest.csv) · [Future refreshes](../reports/phase02b/MANUAL_DOWNLOAD_REQUIRED.md)
2. Read [access and mortgage audit](../reports/phase02b/ACCESS_AND_MACRO.md) before any calibration or final operation. Keep release-age policy development-only. Restricted output can contain counts and integrity results.
3. After authorization, use the feature contract and freshness evidence to confirm the formal 100,000-record and 50-feature gates on the cleaned dataset. [Feature contract](../reports/phase02b/feature_availability_contract.csv) · [Remaining work](BLOCKERS.md)

## Local reproduction

Run from the repository root using the project virtual environment. A fresh clone contains code, evidence and aggregate reports. NYC raw downloads, processed Parquets, restricted labels and normalized caches live in ignored paths. Tests that exercise prior real data require those artifacts locally. Synthetic tests can run independently through the three new Phase 02B test files.

The checked-in JSON can be used as-is for an isolated replay of the restored baseline. If a fresh checkout lacks the ZIPs, recover the exact payloads from the recorded publisher or archival paths. Validate additional releases in a separate reviewed manifest. [Reviewed archive manifest](../reports/phase02b/validated_local_archives.json)

```powershell
.venv/Scripts/python.exe -m pytest tests/test_phase02b.py tests/test_pluto_archive.py tests/test_nyc_access.py -q
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m src.pluto_archive --manifest reports/phase02b/validated_local_archives.json --restricted-inventory --run-dir data/processed/nyc/phase02b/independent_replay
.venv/Scripts/python.exe -m src.pluto_comparison --run-dir data/processed/nyc/phase02b/independent_replay
```

The archive command validates and caches inputs, then writes a price-free development audit Parquet. The separate restricted steps are documented in the access audit. Confirm launch-time paths, Git state and the current phase ledger before making changes.

## Latest handoff — Phase 03

Phase 03 is complete. Start with [Phase 03 verification](../reports/phases/phase_03.md) and [project state](PROJECT_STATE.json). The local phase output contains 106,270 verified rows and 59 predictors with deterministic checksums. The earlier Phase 02B material above documents source acquisition and the historical baseline. Phase 04 requires explicit authorization. Keep evaluation target access restricted.

## Latest handoff — Phase 04

Phase 04 is complete. Start with the [split diagnostics](../reports/split_diagnostics.md) and [split verification](../reports/phase04/deterministic_verification.json). Use the frozen chronological unseen-parcel protocol, and label the auxiliary folds explicitly. Row-level manifests are under the ignored data/splits directory. Phase 05 requires explicit authorization.

## Latest handoff - Phase 05

Phase 05 passed its gate. Start with [Phase 05 evidence](../reports/phases/phase_05.md), [preprocessing decisions](../reports/preprocessing_decisions.md) and [verification](../reports/phase05/verification.json). The common benchmark uses training-only Box-Cox, fold median and a sparse-compatible one-hot preprocessing recipe. The ACRIS evidence is private local data distinguished by its checksum in the aggregate report. Use only eligible prior references within the fold and keep the 2023 and 2024 targets sealed.

## Latest handoff - Phase 06

Phase 06 passed all six required baselines on five expanding folds and the separate frozen 2022 development holdout. [Evidence](../reports/phases/phase_06.md) and [metric policy](../reports/metrics_definition.md) document paired uncertainty and the rare inverse-domain forecast issue addressed by a train-only high bound. Resumable row-level predictions are local under data/processed/nyc/phase06. Keep final and calibration labels sealed.

## Latest handoff - Phase 07

Phase 07 passed its mandatory benchmark, PCA, diagnostic, and numerical-stability gates across all nine prescribed models (`675/675` temporal tuning trials, zero failures). `gbm` leads both pooled OOF (`0.393850` RMSLE) and frozen 2022 (`0.435374` RMSLE) over every single model and Phase 06 baseline; PCA degraded all three tested model families (`pca = off` retained). Box-Cox linear instability was traced to unbounded continuous covariates (`lotfront`) and eliminated by training-only pre-prediction covariate bounds. Cached `0287fb804d7ca304` OOF (`34,201 × 9`) and `2022` (`22,393 × 9`) predictions and nine verified `.joblib` candidates feed directly into Phase 08; keep `2023` calibration and `2024` final labels sealed.

## Latest handoff - Phase 08

Phase 08 is complete (`198 passed, 15 subtests passed`). Exhaustive `511`-subset evaluation (`1,022` dollar/log combinations), simplex optimization, regularized/robust/nonlinear stacking, observable-only MoE routing, residual covariance analysis, and `1,000`-block bootstrap intervals selected `huber_log_stack_top5` (`gbm+xgboost+lightgbm+forest+catboost` in `log1p` space; `0.377767` nested OOF RMSLE, `0.431915` frozen 2022 RMSLE, `R² 0.6809`, `models/nyc/phase08/selected_ensemble.joblib` verified end-to-end in `1.246s` with `6.33e-08` USD parity). Local downstream Phase 08 prediction parquets sit in `data/processed/nyc/phase08/`. Per Masterplan §§14–16, Phase 09 (Analyses A/B/E) and Phase 10 (Analyses C/D/F) precede Phase 11 calibration; keep `2023` and `2024` targets sealed.

## Latest handoff - Phase 09

Phase 09 (Analyses A, B, and E) is complete (`202 passed, 15 subtests passed`, `protected_targets_opened = false`). Executed 16 domain/proxy ablations with transitive enforcement of derived ratios ([`ablation_groups.csv`](../reports/ablation_groups.csv)), train-only MI curve `k = 3..59` plus compact `k = 35` re-tuning ([`feature_selection.csv`](../reports/feature_selection.csv)), 7 CSV-reconciled visualizations ([`viz_summary.md`](../reports/viz_summary.md)), extended segment/tail breakdowns ([`segment_errors.csv`](../reports/segment_errors.csv)), privacy-safe hardest cases ([`hardest_houses.csv`](../reports/hardest_houses.csv)), raw PLUTO provenance tracing `lotfront = 9170.17` to upstream `18V1–24v4` (`63.0` in `26v3`), extended `with/without 2019` PSI/shift diagnostics, and `100`-bootstrap coefficient stability on `huber_log_stack_top5` (confirming `-0.0110` LightGBM coefficient is collinearity noise around zero at `VIF = 53.05`). The Phase 09 checkpoint kept the top-five stacker provisional and both protected target stores closed.

## Latest handoff - Phase 10

Phase 10 (Analyses C, D, and F) is complete (`206 passed, 15 subtests passed`, `protected_targets_opened = false`). Benchmarked `13` models across warm/cold/batch latency, estimator vs full serving footprint, and programmatic Pareto frontiers ([`analysis_c_efficiency.md`](../reports/phase10/analysis_c_efficiency.md)); generated `3k–50,906` learning curves (marking `100k`/`200k` `N/A`), `25/50/75%` recency subsets, and intra-NYC borough-local comparisons; executed `85` perturbation runs with coherent ratio recomputation, cross-borough shift, and heuristic `ood_detector.joblib` screening (`4.84%` `2022` warned, [`analysis_d_robustness.md`](../reports/phase10/analysis_d_robustness.md)); and verified 3-stage exact SHAP (`<1e-4` additivity, e2e `8.88e-15`), feasible PDP/ICE/ALE, CatBoost native vs OHE, and socioeconomic quartile equity checks ([`interpret_summary.md`](../reports/interpret_summary.md), [`analysis_f_interpretability.md`](../reports/phase10/analysis_f_interpretability.md)). The project owner approved Phase 10 before the Phase 11 predictor lock.

## Latest handoff - Phase 13B

All 261 tests pass on Python 3.12 and 3.14. All 51 production HTTP checks and 10 Chrome checks pass. The historical PLUTO, Census, ACRIS and leakage replay remains open, so Phase 13B is **IN_PROGRESS**. Do not use `integrated_sales.parquet` for modelling, calibration or serving. The predictor, intervals and Phase 12 evidence are unchanged. Work is on `remediation/phase-13b-reliability-audit`, and data stays outside Git. Do not start Phase 14 automatically. [Audit](../reports/phase13b/END_TO_END_AUDIT.md) · [Tests](../reports/phase13b/END_TO_END_TEST_REPORT.md)

## Final submission

The report is `deliverables/final_report/PID7_Nexus.pdf`. The team asked for no slides. Interface text was simplified, and displayed results and limits now come from the API. All 267 tests pass in a fresh checkout. The public repository does not contain the app data. Phase 13B remains **IN_PROGRESS** because the full historical replay has not been run. [Release checks](../RELEASE_VERIFICATION.md)
