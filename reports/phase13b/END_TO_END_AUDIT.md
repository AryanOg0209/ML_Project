# Phase 13B end-to-end audit

**Status: all tests pass; the scientific audit is still in progress.** The 10 runtime files, 33 source files and Phase 04 fold files match their recorded hashes. The historical PLUTO, Census, ACRIS and leakage replay is not complete. Data stays outside Git.

## Result

- The predictor lock and its 10 source files are valid. All 16 locked artifacts match. [Integrity results](integrity.json)
- All 23 Phase 12 aggregate files and both figures match their receipts. No 2024 row-level outcomes were opened and no model was tuned.
- Of 35 Phase 10 artifacts, 24 differ only in line endings. None differ in content.
- The locked models reproduced the saved Phase 13 example estimates and intervals on macOS within a relative tolerance of 1e-9. [Tests](../../tests/test_phase13b_reliability.py)
- The full suite went from 208 passed and 23 failed to 261 passed and 0 failed, including 30 new tests. Python 3.12 and 3.14 have the same totals. [Test report](END_TO_END_TEST_REPORT.md)

## Coverage of the requested audit

| Area | Result |
|---|---|
| Lock, models and Phase 12 evidence | Hashes checked; all match |
| Row and feature totals | Recalculated from saved aggregates only |
| Source files and Phase 02 join | All 33 source hashes match. The rebuilt join matches three saved report tables |
| Deduplication, historical features and leakage | Development checks passed: no parcel is in more than one active role, no exact parcel/date/price duplicates, no price or assessment columns by name, and no held-out price groups. All 36,717 comparables are active training sales with matching prices, and each was published after its sale. The full source-level replay was not run |
| Training, splits, tuning, stacking and PCA | Phase 04 folds rebuilt with exact hashes. The saved Phase 08 forecast was replayed on 2022 data. No retraining |
| Inference, API validation and CSV batch | Tested through the production app |
| Python, API, Streamlit and batch agreement | Limited and full mode pass |
| Live HTTP | 51 production checks passed with verified data. An earlier 32 checks covered the missing-file state and a test-only server |
| Comparables | Production lookup, date cutoff, Staten Island and missing-coordinate cases pass. The reference was not rebuilt from its source |
| Intervals | Saved Q4 2023 comparison reviewed. No new method fitted |
| Error causes and model improvements | Existing evidence reviewed. No new experiments |
| Market suppression | Production publication-date check passes. The full suppression rule was code-reviewed |
| Explanations | API contract states that individual SHAP values are unavailable. No new method tested |
| Browser | 10 Chrome checks pass across all six pages, with no console errors. [Log](browser_e2e.txt) |
| Security | Existing upload checks reviewed. Limited search for common secret patterns found no matches. This was not a full security audit |
| Clean setup | Dependencies and tests checked on Python 3.12.4 and 3.14.5. Production server checked on 3.14.5 |

[Issues](ISSUE_REGISTER.csv) · [Changes](REMEDIATION_REPORT.md) · [Remaining limits](REMAINING_LIMITATIONS.md)
