# CasaCast — Comprehensive Repository Audit & Technical Baseline

**Author:** Implementation Agent  
**Date:** 2026-11-29  
**Execution Environment:** Windows 11 (AMD64), Python 3.13.14  
**Git Commit Audited:** `ec74cb9` (HEAD)  
**Authoritative Standards:** `Topic7_Real_Estate_Prices.pdf` and `CasaCast_Implementation_Masterplan.md`

---

## 1. Executive Summary

A comprehensive, zero-assumption audit of the CasaCast codebase was performed on 2026-11-29. 

The repository contains a functional, well-structured machine learning prototype predicting residential property prices using the **Ames Housing Dataset** (Dean De Cock, 2011). The prototype features a full data engineering pipeline, a 9-model benchmark zoo (Ridge, PCA+Ridge, Decision Tree, Random Forest, AdaBoost, GBM, XGBoost, LightGBM, CatBoost), four in-depth empirical analyses (A, B, C, F), and dual user interfaces (FastAPI backend with a vanilla ES6 single-page application and a Streamlit dashboard).

**Critical Audit Finding:**  
While the existing prototype is functional and internally consistent for Ames Housing, it **cannot be accepted as the primary submission for the course project** under the authoritative requirements set forth in `Topic7_Real_Estate_Prices.pdf`. Page 1 of the official brief explicitly states:
> *"Toy datasets and small, commonly used benchmark datasets (for example, the Ames Housing dataset with roughly 1,500 rows, the Boston Housing dataset, or the King County file with roughly 21,000 rows) are not accepted as the primary dataset. The dataset must be large and real: at least 100,000 records ... and 50+ features available for modelling."*

To satisfy all grading criteria while preserving the working assets, an isolated **legacy namespace** (`configs/ames_legacy.yaml`, `models/ames_legacy/`, `reports/ames_legacy/`) has been established. The Ames pipeline will serve as a fast smoke test and comparative prototype, while Phase 01–14 will acquire, clean, and model a compliant large-scale dataset (NYC Department of Finance sales joined with DCP PLUTO parcel data).

---

## 2. Hardware and Execution Environment Profile

All hardware specifications were measured directly using system diagnostics:
- **Operating System:** Windows 11 Home / Pro (AMD64)
- **Python Version:** 3.13.14 (`.venv\Scripts\python.exe`)
- **CPU:** 13th Gen Intel(R) Core(TM) i7-1360P (12 Physical Cores: 4 Performance + 8 Efficiency, 16 Logical Processors)
- **RAM:** 16,454,352 KB Visible (~16.0 GB total physical memory; ~3.0 GB free under baseline load)
- **Disk Storage (C:):** 449.06 GB Used, **323.57 GB Free** (ample headroom for large-scale raw and partitioned parquet datasets)
- **GPU Acceleration:** Intel(R) Iris(R) Xe Graphics (Integrated, 2.0 GB shared memory). No discrete NVIDIA CUDA GPU detected (`nvidia-smi` not found). All ML pipelines will run with thread-capped CPU parallelism.

---

## 3. Dependency and Tooling Verification

Dependencies in `.venv` were audited via `uv pip list`. Key package versions:
- `scikit-learn`: `1.9.1`
- `xgboost`: `3.4.1`
- `lightgbm`: `4.7.0`
- `catboost`: `1.2.10`
- `numpy`: `2.5.5`
- `pandas`: `3.1.1`
- `scipy`: `1.18.1`
- `shap`: `0.54.1`
- `fastapi`: `0.165.0`
- `uvicorn`: `0.54.0`
- `streamlit`: `1.67.0`
- `plotly`: `7.2.0`
- `pytest`: `9.2.0` (installed and verified in Phase 00)

Import checks across all 12 core libraries execute cleanly with zero runtime warnings or missing dynamic libraries.

---

## 4. Codebase and Data Asset Inventory

### 4.1 Data Asset
- `data/raw/AmesHousing.csv`: 2,931 lines (1 header + 2,930 observations), 80 raw features + 2 identifier columns (`Order`, `PID`) + `SalePrice`.
- SHA-256: `FB12807019D0CA6F647F7668440FD03005B649C7C2A132B0A6FC5CF3F6D1A324`.
- Outlier filtering in `src/data.py`: `GrLivArea <= 4000` drops exactly 5 houses, leaving **2,925 cleaned rows**.
- Split: Stratified 80/20 train/test partition on target price quintiles (`pd.qcut(raw[TARGET], 5)`) yields **2,340 train rows** and **585 held-out test rows**.

### 4.2 Serialized Models
All nine models exist in `models/` as serialized `.joblib` pipelines, accompanied by `models/metadata.json`:
1. `ridge_baseline.joblib` (7.8 KB, 224 coefficients)
2. `pca__ridge.joblib` (192.8 KB, 108 PCs)
3. `decision_tree.joblib` (13.2 KB, 275 nodes)
4. `random_forest.joblib` (23.4 MB, 1,317,345 nodes across 457 trees)
5. `adaboost.joblib` (1.5 MB, 66,372 nodes)
6. `gradient_boosting.joblib` (874.2 KB, 34,603 nodes)
7. `xgboost.joblib` (678.6 KB, 46,977 nodes)
8. `lightgbm.joblib` (275.9 KB, 14,418 nodes)
9. `catboost.joblib` (285.2 KB, 74,718 oblivious nodes)

---

## 5. Audit of Legacy Claims vs. Code Implementation

A line-by-line inspection comparing `ONBOARDING_GUIDE.md` against actual implementation revealed the following discrepancies and technical nuances:

| Domain | Onboarding Guide Claim | Actual Observed Implementation | Engineering Resolution |
|---|---|---|---|
| **Engineered Features** | Guide §4.4 states "Thirteen domain features were synthesized" (line 228); §3 states "12 domain features" (line 137). | Exactly **12 features** implemented in `src/data.py`: `TotalSF`, `HouseAge`, `RemodAge`, `IsRemodeled`, `TotalBath`, `TotalPorchSF`, `QualxArea`, `HasGarage`, `HasBsmt`, `HasFireplace`, `HasPool`, `Has2ndFlr`. | Documented discrepancy. Exactly 12 features recorded in `docs/FEATURE_REGISTRY.csv`. |
| **Validation Strategy** | Guide describes "Leakage-Free Pipeline Architecture" with 80/20 random stratified split. | Split is random stratified qcut on price. Does not account for transaction dates (`YrSold` 2006–2010 scattered across partitions). | Official brief mandates chronological / rolling-origin validation. Phase 04 will implement temporal splits. |
| **Test Set Isolation** | Guide presents held-out test set as untouched evaluation. | Audit revealed `X_te`, `y_te` was used in `analysis_ablation.py`, `analysis_viz.py`, `analysis_interpret.py` (permutation importance & SHAP), and test residuals directly computed the serving 80% interval in `src/inference.py`. | Masterplan requires final test set to remain strictly `SEALED` until Phase 12. Calibration set reserved in Phase 04. |
| **Evaluation Metrics** | Guide reports RMSE, MAE, MAPE (mean), R², RMSLE. | `src/metrics.py` calculates mean absolute percentage error (`np.mean(...) * 100`). Does not compute median absolute percentage error (MdAPE), bias, or tail errors. | Brief explicitly requests MdAPE and errors on top/bottom percentiles. Added to Phase 06 metric suite. |
| **Baselines** | Guide treats Ridge as the baseline. | No global mean/median predictor, neighborhood-median predictor, or simple OLS model. | Brief requires mean, neighborhood-median, and simple OLS baselines. Scheduled for Phase 06. |
| **Hardcoded Geography** | UI and inference hardcode Ames neighborhoods ("NAmes", "OldTown", "Edwards"). | `webapp/server.py` and `src/data.py` assume Ames category strings. | New market pipeline (Phase 01–13) will parameterize schemas dynamically. |

---

## 6. Legacy Namespace Isolation

To ensure complete backward compatibility while preventing cross-contamination with the upcoming large-scale dataset:
1. `configs/ames_legacy.yaml` was created with all Ames hyperparameters, paths, and metadata.
2. `models/ames_legacy/` was populated with copies of all 9 model `.joblib` files and `metadata.json`.
3. `reports/ames_legacy/` was populated with copies of all 11 CSV reports, 4 markdown summaries, and 18 figures.
4. Existing tests in `tests/test_pipeline.py` run against the baseline artifacts and pass 100%.

---

## 7. Phase 00 Verification Test Results

A dedicated test suite (`tests/test_phase00_harness.py`) was implemented and executed alongside existing tests:
- **Test Command:** `.\.venv\Scripts\python.exe -m pytest -q`
- **Result:** **12 passed, 15 subtests passed in 4.64s (Exit Code: 0)**
  1. `test_topk_full_feature_control_matches_group_ablation`: PASS
  2. `test_saved_models_reproduce_held_out_batch`: PASS (all 9 models match reference test predictions within dollar rounding tolerance)
  3. `test_integer_dwelling_class_survives_float_csv_and_ui_inputs`: PASS
  4. `test_what_if_matches_estimator_for_living_area_and_garage`: PASS
  5. `test_invalid_uploads_and_houses`: PASS
  6. `test_state_schema_valid`: PASS (all 15 phases 00–14 initialized with valid schemas and status enums)
  7. `test_regression_metrics_hand_calculated`: PASS (RMSE, MAE, MAPE, R2, RMSLE verified against hand-calculated synthetic vectors)
  8. `test_train_only_transforms_no_leakage`: PASS (ColumnTransformer median imputer and scaler verified to fit strictly on training instances without test leakage)
  9. `test_split_integrity_and_disjoint_ids`: PASS (zero index overlap between train and test sets; 2,340 + 585 = 2,925)
  10. `test_id_uniqueness_and_outliers`: PASS (2,930 raw rows, exactly 5 outliers pruned where GrLivArea > 4000)
  11. `test_basic_inference_positive_finite`: PASS (Ridge pipeline outputs finite, positive dollar predictions)
  12. `test_legacy_namespace_integrity`: PASS (configs/ames_legacy.yaml, models/ames_legacy/, reports/ames_legacy/ intact)

---

## 8. Completion Verdict

Phase 00 requirements are fully met:
- Repository and environment audited with real measurements.
- Discrepancies and rubric gaps documented without hallucination.
- Persistent state, decisions, requirements traceability, blockers, data sources, and feature registries created.
- Legacy namespace established and verified.
- Unified CLI (`src/cli.py`) built and operational.
- All 12 verification tests PASS.
