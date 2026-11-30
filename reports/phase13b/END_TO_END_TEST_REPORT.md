
# Phase 13B test report

Environment: macOS, Python 3.14.5 and pinned packages. The full suite also ran on Python 3.12.4.

| Check | Result |
|---|---|
| Full suite before changes, no data | 208 passed, 23 failed ([log](baseline_full_suite.txt)) |
| Original 24 new tests before fixes | 3 passed, 21 failed ([log](regressions_before_fix.txt)) |
| Full suite after fixes, no data | 240 passed, 17 failed ([log](final_full_suite.txt)) |
| **Full suite with runtime data** | **251 passed, 6 failed, 15 subtests passed** ([log](full_suite_with_runtime_data.txt)) |
| Same suite on Python 3.12.4 | 251 passed, 6 failed ([summary](full_suite_python312.txt)) |
| **Production HTTP checks** | **51 passed, 0 failed** ([log](production_http_e2e.txt)) |
| Streamlit | Automated form test passed. Live server health returned `ok` |
| `python -m src.phase13b_audit` | 10 runtime files verified, 35 other files missing |

Two later tests were added after the fixes, for 26 new tests in total. They have no pre-fix result.

## Production checks

The normal `src.cli serve` command ran on port 8010 with all startup checks enabled. The tests covered pages, the example valuation, both input modes, comparable sales and dates, observed-price independence, warnings, invalid input, concurrent requests, what-if, market filters, batch limits and CSV export. The temporary HTTP client is not in the repository.

An earlier attempt on port 8000 reached an older app already running from another folder. Those results were discarded. An [earlier 32-check log](live_http_e2e.txt) covers the missing-file state and a test-only server. It is separate from the production result.

## Remaining failures

| Tests | Failed | First missing input |
|---|---:|---|
| Phase 02 | 5 | Raw source files or `integrated_sales.parquet` |
| Phase 08 | 1 | `data/splits/phase04/verified/summary.json` |

These are recorded as failures, not skips. Restoring files may reveal later failures.

**NOT RUN:** browser interaction, full source-data replay, leakage replay, retraining, new model or interval experiments, and a full security audit.
