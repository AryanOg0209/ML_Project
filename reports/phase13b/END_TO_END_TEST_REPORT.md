# Phase 13B test report

Environment: macOS, Python 3.14.5 and the pinned packages in `requirements.txt`.

| Check | Result |
|---|---|
| `python -m pytest -q` before changes | 208 passed, 23 failed ([log](baseline_full_suite.txt)) |
| Original 24 new tests before fixes | 3 passed, 21 failed ([log](regressions_before_fix.txt)) |
| `python -m pytest -q` after changes | 240 passed, 17 failed, 15 subtests passed ([log](final_full_suite.txt)) |
| `python -m src.phase13b_audit` | Completed. All 45 files in the restoration manifest are missing |

The two later tests for what-if warnings and the Streamlit startup error were added after the fixes, so they have no pre-fix result.

## Live HTTP checks

All 32 checks passed using two Uvicorn servers. [Log](live_http_e2e.txt)

- **Production app, reference missing (9):** research pages worked, and data-dependent routes returned 503.
- **Test-only server (23):** real, verified models handled predictions, invalid inputs, what-if, batch limits and concurrent requests. This server had **no comparable lookup** and bypassed production bundle startup, so it does not verify production predictions.

The temporary client and server scripts were not added to the repository. The log records the results but is not a reusable test runner.

## Remaining failures

| Tests | Failed | Missing input |
|---|---:|---|
| Phase 02 | 5 | Raw source files or `integrated_sales.parquet` |
| Phase 08 | 1 | `data/splits/phase04/verified/summary.json`, the first missing file reached |
| Phase 11 and 11 review | 3 | `comparable_reference.parquet` |
| Phase 13 | 8 | `comparable_reference.parquet`. Some tests also need market data |

These are recorded as failures, not skips. Restoring the first missing file may reveal later failures.

## New test coverage

The 26 new tests cover invalid numbers, cache isolation, floor warnings, observed-price independence, saved-response reproduction, limited-mode Python/API/batch agreement, evidence checks, 503 responses, what-if floor warnings, the Streamlit startup error and the required comparable reference. Model tests use real, checksum-verified models and no comparable lookup. This setup is test-only and does not bypass production startup checks.

**NOT RUN:** real-data comparable lookup, full data replay, retraining, production predictions on a live server, a browser test, and production Streamlit with complete data.
