# Phase 13B test report

Environment: macOS, Python 3.14.5 and the pinned packages in `requirements.txt`.

| Check | Result |
|---|---|
| `python -m pytest -q` before changes | 208 passed, 23 failed ([log](baseline_full_suite.txt)) |
| New tests before fixes | 3 passed, 21 failed ([log](regressions_before_fix.txt)) |
| `python -m pytest -q` after changes | 238 passed, 17 failed, 15 subtests passed ([log](final_full_suite.txt)) |
| `python -m src.phase13b_audit` | Completed. All 45 files in the restoration manifest are missing |

## Remaining failures

| Tests | Failed | Missing input |
|---|---:|---|
| Phase 02 | 5 | Raw source files or `integrated_sales.parquet` |
| Phase 08 | 1 | `data/splits/phase04/verified/summary.json`, the first missing file reached |
| Phase 11 and 11 review | 3 | `comparable_reference.parquet` |
| Phase 13 | 8 | `comparable_reference.parquet`. Some tests also need market data |

These are recorded as failures, not skips. Restoring the first missing file may reveal later failures.

## New test coverage

The 24 new tests cover invalid numbers, cache isolation, floor warnings, observed-price independence, saved-response reproduction, limited-mode Python/API/batch agreement, evidence checks, 503 responses and the required comparable reference. Model tests use real, checksum-verified models and no comparable lookup. This setup is test-only and does not bypass production startup checks.

**NOT RUN:** real-data comparable lookup, full data replay, retraining, a live server test, a browser test, and production Streamlit with complete data. The what-if floor warning and Streamlit's new startup error path were not tested separately.
