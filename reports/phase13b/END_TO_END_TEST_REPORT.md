
# Phase 13B test report

Environment: macOS, Python 3.14.5 and pinned packages. The full suite also ran on Python 3.12.4.

| Check | Result |
|---|---|
| Full suite before changes, no data | 208 passed, 23 failed ([log](baseline_full_suite.txt)) |
| Original 24 new tests before fixes | 3 passed, 21 failed ([log](regressions_before_fix.txt)) |
| Full suite after fixes, no data | 240 passed, 17 failed ([log](final_full_suite.txt)) |
| Full suite with 10 runtime files | 251 passed, 6 failed ([log](full_suite_with_runtime_data.txt)) |
| **Final full suite, Python 3.14.5** | **261 passed, 0 failed, 15 subtests passed** ([summary](full_suite_complete.txt)) |
| **Final full suite, Python 3.12.4** | **261 passed, 0 failed, 15 subtests passed** ([summary](full_suite_python312.txt)) |
| **Production HTTP checks** | **51 passed, 0 failed** ([log](production_http_e2e.txt)) |
| **Chrome browser checks** | **10 passed, 0 failed** ([log](browser_e2e.txt)) |
| Streamlit | Automated form test passed. Live server health returned `ok` |
| `python -m src.phase13b_audit` | 43 of 45 files match recorded hashes. The other two have no recorded file hash and were checked as described below |

There are 30 new tests. Two have no pre-fix result. The saved-model path test failed before its fix and passed after it. No tests were skipped.

## Production checks

The normal `src.cli serve` command ran on port 8010 with all startup checks enabled. The tests covered pages, the example valuation, both input modes, comparable sales and dates, observed-price independence, warnings, invalid input, concurrent requests, what-if, market filters, batch limits and CSV export. The temporary HTTP client is not in the repository.

An earlier attempt on port 8000 reached an older app already running from another folder. Those results were discarded. An [earlier 32-check log](live_http_e2e.txt) covers the missing-file state and a test-only server. It is separate from the production result.

## How the last six failures were resolved

**Phase 08 (1 test).** `generate_folds()` rebuilt the Phase 04 fold files from the verified `manifest.parquet`. `folds.parquet` and `fold_purges.parquet` match their recorded hashes exactly. `summary.json` is a copy of the tracked `split_summary.json`. The official Phase 04 verifier returned the saved receipt. No 2023–2024 prices were used. The canonical schema is the tracked copy and matches the predictor lock.

With those files in place, the test found a real defect: saved ensembles contained Windows paths. `src/phase08_ensemble.py` now converts the separators before its unchanged model hash check. The same conversion was made in `src/phase09_viz_errors.py`, but that error-analysis command was not rerun. The Phase 08 replay now matches the published 2022 metrics.

**Phase 02 (5 tests).** All 33 public source files were downloaded again and match `source_manifest.csv`. The integrated dataset was rebuilt in a separate copy with report writing off. It has 499,775 sales and used 858,312 PLUTO lots. Recalculated coverage, eligibility and reconciliation tables match the saved CSVs within a relative tolerance of 1e-9. `integrated_sales.parquet` has no original file hash, so the match is based on these tables, not its bytes. The rebuilt file's SHA-256 is `780bbd85895be2b2c385a4f21a0486676d6a9e9835d9eb7e23cbf71708f9c7d2`.

The Phase 02 dataset is provisional and contains later property facts and 2024 sale prices. It was used only for the Phase 02 regression tests and aggregate checks. **Do not use it for modelling, calibration or serving.** The one-off restoration scripts are not in the repository.

## Final error check

Tests reproduced and then verified fixes for three more defects: the macOS/Linux download command, Windows paths and line endings in the Phase 07 verifier, and the browser icon 404. The Phase 07 test checks all nine saved models, then stops at the first missing prediction cache. It is not a full Phase 07 replay. The smoke, split-validation, inference, API, UI and batch commands passed in a separate copy.

Development checks passed: no parcel is in more than one active role, no exact parcel/date/price duplicates, no price or assessment columns by name, and no held-out price groups. All 36,717 comparables are active training sales with matching prices, and each was published after its sale. These one-off checks used local data and are not a saved audit command.

The Phase 09 error-analysis command stopped because a Phase 07 prediction cache is missing.

**NOT RUN:** the full historical PLUTO, Census and ACRIS replay, full leakage replay, retraining, new model or interval experiments, and a full security audit.
