# Phase 07 Verification Report

## Scope

Benchmarked nine common-input regression models (`ridge`, `pca_ridge`, `tree`, `forest`, `adaboost`, `gbm`, `xgboost`, `lightgbm`, `catboost`) across all five Phase 04 expanding unseen-parcel folds and evaluated tuned candidates on frozen `2022` development validation (`n = 22,393`), alongside PCA comparison, seed sensitivity, alternative split diagnostics, pipeline sensitivities, and Box-Cox linear numerical instability root-cause verification.

## Outcome

- **Gate status**: **PASSED** (`25/25` Phase 07 tests passed in `2.84s`; full repository suite passed `191 passed, 15 subtests passed in 8.45s` with `3` expected Phase 05 `ConstantInputWarning`s; `protected_targets_opened = false`).
- **Leader**: **`gbm`** leads all nine models and all six Phase 06 baselines on pooled OOF RMSLE (`0.393850` vs next-best `xgboost` `0.396991`, paired diff `-0.003141`, `95% CI [-0.005261, -0.000895]`) and frozen 2022 RMSLE (`0.435374` vs next-best `forest` `0.441242`, paired diff `-0.005868`, `95% CI [-0.008014, -0.003588]`), with `2022` MAE `$247,240`, RMSE `$752,077`, MdAPE `14.02%`, and `R² = 0.6406`.

## Commands & Checks Executed

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m src.phase07_instability
.\.venv\Scripts\python.exe -m src.phase07_verify
.\.venv\Scripts\python.exe -m pytest tests/test_phase07.py -v -p no:cacheprovider
```

- `tests/test_phase07.py`: **25 passed in 2.84s** (recipe bounds across all 9 models, training-only PCA leakage resistance, Box-Cox inverse finiteness, row-weighted OOF selection, candidate serialization parity across all 9 `.joblib` files, covariate input bounding leakage guard, and SHA-256 verification of every persisted CSV/JSON/PNG artifact and prediction parquet).
- Tuning completion verified: `675 / 675` trials (`135 / fold × 5 folds`), `0` failed trials, `60` PCA assessments, `70` seed assessments (`seeds = 7, 42, 123`), `70` Phase 04 alternative split runs, `25` sensitivity runs (`huber`, `squared_error`, feature interactions, CatBoost native categoricals).

## Key Verified Artifacts

| Artifact | Purpose | Key Verification Result |
| :--- | :--- | :--- |
| [model_selection.md](../model_selection.md) | Comprehensive Phase 07 model, PCA & instability report | Complete verified benchmark & diagnostic tables |
| [cv_benchmark.csv](../cv_benchmark.csv) | Pooled OOF & 2022 benchmark across 9 models + 6 baselines | `gbm` rank #1 on OOF (`0.393850`) and 2022 (`0.435374`) |
| [pca_sweep.csv](../pca_sweep.csv) | PCA thresholds (`off, 0.90, 0.95, 0.99`) across `ridge/tree/lightgbm` | PCA degrades all 3 families (`pca_pooled.csv`) |
| [search_trials.csv](../search_trials.csv) | Full 675 tuning trial log with SHA-256 checksums | `675/675` valid, zero missing folds |
| [numerical_instability.csv](numerical_instability.csv) | Tail & cap frequency audit across all 9 models | Only `ridge`/`pca_ridge` hit Box-Cox cap (`7` trees = `0`) |
| [instability_mitigations.csv](instability_mitigations.csv) | Raw uncapped vs capped vs train-bounded covariate Ridge | Queens outlier `$75.13B` uncapped -> `$57.19M` max (`RMSE $773,378`, `R² 0.6200`) |
| [segment_errors.csv](segment_errors.csv) | Price-segment (`Q1..Q5`) breakdown across 9 models | `gbm` dominates `Q5` (`0.34337`); `adaboost`/`xgboost`/`forest` lead `Q1` |
| [sensitivity_pooled.csv](sensitivity_pooled.csv) | Huber/MSE loss, interaction & native encoding pooled summary | Huber `gbm` `0.393093` OOF RMSLE, `$939,869` RMSE |
| [model_registry.json](model_registry.json) | 9 fitted `2019–2021` `.joblib` candidates & holdout SHA-256s | 9/9 round-trip prediction parity verified |
| [verification.json](verification.json) | SHA-256 manifest of all Phase 07 artifacts & counts | `protected_targets_opened: false` |
| [resources.json](resources.json) | Measured CPU/wall time, peak RAM & disk cache | `5,156.47s` CPU, `2,034.16s` wall, `1.96 GB` peak worker RSS, `124.87 MB` cache |

## Traceability & Next Phase

- Requirements `REQ-MOD-01`, `REQ-MOD-02`, `REQ-MOD-03`, and `REQ-MOD-04` satisfied (`PASS`) with verified evidence.
- **Next**: Proceed to Phase 08 (`Cross-model ensembles, combinations and model selection`), keeping `2023` calibration and `2024` final-test labels sealed.
