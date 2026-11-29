# Phase 00 — Repository Audit, Baseline Reproduction and Engineering Harness

**Status:** COMPLETE  
**Prerequisites:** Access to existing repository, `Topic7_Real_Estate_Prices.pdf`, `ONBOARDING_GUIDE.md`, and `CasaCast_Implementation_Masterplan.md` (all verified present and fully read).

---

### Implemented Changes
- `configs/ames_legacy.yaml`: Preserves configuration parameters for the original Ames Housing prototype.
- `models/ames_legacy/`: Isolated copies of all 9 trained `.joblib` model pipelines and `metadata.json`.
- `reports/ames_legacy/`: Isolated copies of all benchmark CSVs, summaries, and diagnostic figures.
- `docs/IMPLEMENTATION_MASTERPLAN.md`: Stored masterplan specification for project execution.
- `docs/PROJECT_STATE.json`: Persistent project state ledger covering phases 00 through 14.
- `docs/DECISIONS.md`: Engineering decision log documenting DEC-001 through DEC-005.
- `docs/REQUIREMENTS_TRACEABILITY.csv`: Traceability matrix mapping all 36 rubric requirements from Topic 7 to project phases.
- `docs/BLOCKERS.md`: Dependency and blocker tracking ledger recording BLK-001 (Ames dataset exclusion).
- `docs/DATA_SOURCES.md`: Provenance registry for Ames Housing, NYC DOF/PLUTO, and UK HMLR/EPC.
- `docs/FEATURE_REGISTRY.csv`: Initial 89-feature catalog with source, dtype, group, and leakage metadata.
- `docs/repo_audit.md`: Comprehensive audit report on environment, hardware, code, and rubric gaps.
- `.gitignore`: Enhanced to ignore runtime caches, large raw datasets, environment files, and logs.
- `src/cli.py`: Unified command-line interface supporting `repo-audit`, `smoke`, `test`, `verify-phase`, and `verify-all`.
- `tests/test_phase00_harness.py`: Automated test harness validating metrics, leak-free preprocessing, disjoint splits, ID uniqueness, state schema, and legacy integrity.

---

### Commands Actually Run
1. `git status` — Clean working tree, untracked PDF/masterplan noted (Exit code: 0).
2. `git log -n 5 --oneline` — Checked commit history, HEAD at `ec74cb9` (Exit code: 0).
3. `Get-CimInstance Win32_Processor / Win32_OperatingSystem / PSDrive C` — Measured CPU (i7-1360P, 16 logical cores), RAM (16.0 GB total, ~3.0 GB free), Disk (323.57 GB free on C:) (Exit code: 0).
4. `uv pip list --python .\.venv\Scripts\python.exe` — Audited 65 installed packages in virtual environment (Exit code: 0).
5. `uv pip install pytest --python .\.venv\Scripts\python.exe` — Installed `pytest==9.2.0`, `iniconfig==2.3.1`, `pluggy==1.7.0`, `pygments==2.21.0` (Exit code: 0).
6. `.\.venv\Scripts\python.exe -m src.cli repo-audit` — Executed CLI environment and artifact audit (Exit code: 0).
7. `.\.venv\Scripts\python.exe -m src.cli smoke` — Executed fast smoke pipeline on 200 samples (Exit code: 0, runtime: 2.21s).
8. `.\.venv\Scripts\python.exe -m pytest -q` — Ran regression test suite: 12 passed, 15 subtests passed in 4.64s (Exit code: 0).

---

### Tests
- **T00 (Repository inventory, actual imports, smoke pipeline and state schema valid):** PASS
  - `test_pipeline.PipelineTests.test_topk_full_feature_control_matches_group_ablation`: PASS
  - `test_pipeline.PipelineTests.test_saved_models_reproduce_held_out_batch`: PASS (all 9 models matched reference test predictions)
  - `test_pipeline.PipelineTests.test_integer_dwelling_class_survives_float_csv_and_ui_inputs`: PASS
  - `test_pipeline.PipelineTests.test_what_if_matches_estimator_for_living_area_and_garage`: PASS
  - `test_pipeline.PipelineTests.test_invalid_uploads_and_houses`: PASS
  - `test_phase00_harness.Phase00HarnessTests.test_state_schema_valid`: PASS (all 15 phases initialized with valid schema)
  - `test_phase00_harness.Phase00HarnessTests.test_regression_metrics_hand_calculated`: PASS (RMSE, MAE, MAPE, R2, RMSLE exact matches to hand calculations)
  - `test_phase00_harness.Phase00HarnessTests.test_train_only_transforms_no_leakage`: PASS (Median imputer and standard scaler fit on train only)
  - `test_phase00_harness.Phase00HarnessTests.test_split_integrity_and_disjoint_ids`: PASS (0 intersection between train and test indices)
  - `test_phase00_harness.Phase00HarnessTests.test_id_uniqueness_and_outliers`: PASS (2,930 raw, exactly 5 outliers > 4000 sq ft pruned)
  - `test_phase00_harness.Phase00HarnessTests.test_basic_inference_positive_finite`: PASS (Ridge pipeline outputs finite dollar prediction > $10,000)
  - `test_phase00_harness.Phase00HarnessTests.test_legacy_namespace_integrity`: PASS (configs, models, and reports verified in `ames_legacy`)
- **Total Test Summary:** 12 passed, 15 subtests passed, 0 failed, 0 errors, 0 skipped.

---

### Scientific Evidence
- **Raw Ames Dataset:** 2,930 rows, 80 raw features.
- **Cleaned Ames Dataset:** 2,925 rows after dropping 5 houses where `GrLivArea > 4000`.
- **Stratified Split:** 2,340 training rows (80%), 585 test rows (20%).
- **Engineered Features Count:** Exactly 12 domain features in code (`TotalSF`, `HouseAge`, `RemodAge`, `IsRemodeled`, `TotalBath`, `TotalPorchSF`, `QualxArea`, `HasGarage`, `HasBsmt`, `HasFireplace`, `HasPool`, `Has2ndFlr`), resolving the documentation discrepancy where Guide line 137 claimed 12 and line 228 claimed 13.
- **Encoded Feature Width:** 224 columns after `ColumnTransformer` (median impute + standard scale for numerics, mode impute + one-hot encoder for categoricals with min_frequency=10).
- **Baseline CatBoost Leaderboard:** CV RMSLE 0.1131 ± 0.009, test RMSE $17,986, test MAE $11,248, test MAPE 6.87%, test R² 0.9490, single-row latency 4.26 ms, disk size 285 KB.
- **Baseline Ridge Leaderboard:** CV RMSLE 0.1156 ± 0.010, test RMSE $18,256, test MAE $12,543, test MAPE 7.62%, test R² 0.9475, single-row latency 3.93 ms, disk size 7.8 KB.
- **Leakage Finding:** Held-out test set was evaluated across all ablation studies, visualization, permutation importance, SHAP, and interval calibration. Masterplan protocol will enforce strictly `SEALED` final test set until Phase 12 for the new primary dataset.

---

### Decisions and Alternatives
- **DEC-001 (Legacy Namespace):** Isolated Ames prototype under `configs/ames_legacy.yaml`, `models/ames_legacy/`, `reports/ames_legacy/`. Alternative considered: deleting Ames code (rejected: would lose working baseline and test validation).
- **DEC-002 (Rubric Primacy):** Official brief (`Topic7_Real_Estate_Prices.pdf`) is authoritative over `ONBOARDING_GUIDE.md`. Alternative considered: claiming Ames meets requirements (rejected: violates explicit ban on Ames on p. 1).
- **DEC-003 (Holdout Integrity):** Mandated 3-way partition (train, validation, calibration) with sealed final test. Alternative considered: repeated testing on single holdout (rejected: causes optimistic selection bias).
- **DEC-004 (Tooling):** Standardized on `pytest` installed via `uv`.
- **DEC-005 (Unified CLI):** Implemented `src/cli.py` for reproducible automation.

---

### Requirement Traceability
- `REQ-DATA-04` (Exclusion of toy/small benchmark datasets as primary): **PASS** (isolated via DEC-001).
- `REQ-DATA-01`, `REQ-DATA-02`, `REQ-DATA-03`: PENDING (scheduled for Phase 01–03).
- All 36 requirements documented and mapped in `docs/REQUIREMENTS_TRACEABILITY.csv`.

---

### Manual Action Needed
None at this time. All Phase 00 tasks executed locally and verified.
*(Note for upcoming Phase 01: The agent will test public downloads of NYC DOF Annualized Sales and PLUTO parcel data. If network access requires manual download, exact file links and target paths will be provided.)*

---

### Ledger and Manifest Updated
- `docs/PROJECT_STATE.json`: Updated Phase 00 status to `COMPLETE`, active_phase set to `01`, next_action set to `"Select dataset and define prediction contract (Phase 01)"`.
- Hashes recorded:
  - `data/raw/AmesHousing.csv`: `FB12807019D0CA6F647F7668440FD03005B649C7C2A132B0A6FC5CF3F6D1A324`
  - `models/ames_legacy/metadata.json`: `3A8387226577C346E53160F0756A62CF84D17B73A5001B5A260B3900DB1FB884`
  - `reports/ames_legacy/benchmark.csv`: `88FEED1E92B931795FF8ED907C5F3AB2E727800BC7691E89F512D866FE6FE052`
  - `reports/ames_legacy/test_predictions.csv`: `6C553DFC642E38152CA5F9E17E14D85C814E1C3FA7F0B9D911D4C95749B5E04F`

---

### Next Phase
Phase 01 — Select the dataset and define the prediction contract
*(Will begin only upon user instruction: "Implement the next phase.")*
