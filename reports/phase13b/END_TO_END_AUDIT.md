# Phase 13B end-to-end audit

**Status: BLOCKED.** The identified code defects are fixed. Full verification needs data that is not stored in Git. The app cannot make predictions from this checkout until `comparable_reference.parquet` is restored.

## Result

- The predictor lock and its 10 source files are valid. Fifteen of 16 locked artifacts match. The comparable reference is missing. [Integrity results](integrity.json)
- All 23 Phase 12 aggregate files and both figures match their receipts. No 2024 row-level outcomes were opened and no model was tuned.
- Of 35 Phase 10 artifacts, 24 differ only in line endings. None differ in content.
- The locked models reproduced the saved Phase 13 example estimates and intervals on macOS within a relative tolerance of 1e-9. [Tests](../../tests/test_phase13b_reliability.py)
- The full suite went from 208 passed and 23 failed to 240 passed and 17 failed. The final total includes 26 new tests. The 17 failures need external data. [Test report](END_TO_END_TEST_REPORT.md)

## Coverage of the requested audit

| Area | Result |
|---|---|
| Lock, models and Phase 12 evidence | Hashes checked, except the missing reference |
| Row and feature totals | Recalculated from saved aggregates only |
| Source files, joins, deduplication and leakage | BLOCKED: row-level replay needs external data |
| Training, splits, tuning, stacking and PCA | Existing tests run. No retraining or full replay |
| Inference, API validation and CSV batch | Tested with real models and no comparable lookup |
| Python, API and batch agreement | Limited-mode prediction checked in the new tests |
| Full-mode API, batch and Streamlit agreement | BLOCKED in the production integration tests |
| Live HTTP | 32 checks passed: 9 on the production app without the reference, and 23 on a test-only server with real models |
| Comparables | Code reviewed. Real-data lookup is BLOCKED |
| Intervals | Saved Q4 2023 comparison reviewed. No new method fitted |
| Error causes and model improvements | Existing evidence reviewed. No new experiments |
| Market suppression | Code reviewed. Real-data replay is BLOCKED |
| Explanations | API contract states that individual SHAP values are unavailable. No new method tested |
| Security | Existing upload checks reviewed. Limited search for common secret patterns found no matches. This was not a full security audit |
| Clean setup | Dependencies installed and tests ran on Python 3.14. Production startup is BLOCKED |

[Issues](ISSUE_REGISTER.csv) · [Changes](REMEDIATION_REPORT.md) · [Remaining limits](REMAINING_LIMITATIONS.md)
