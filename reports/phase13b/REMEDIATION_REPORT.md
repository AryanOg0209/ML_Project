# Phase 13B changes

The first code checkpoint is `0b2f3e4`, based on `241ecd3`. Locked source, models, interval parameters and Phase 12 evidence were not changed.

| Issue | Change | Reason |
|---|---|---|
| 13B-01 | Added `src/portability.py` and used it for the Phase 10 startup check | Windows receipts failed after Git converted text to LF. Content changes and binary changes still fail |
| 13B-02, 13B-03 | Reject NaN, infinity and overflowing integers in `ValuationInput` | Invalid values must not become missing values or cause a 500 response |
| 13B-04 | Return a copy of each cached prediction | One caller must not change another caller's result |
| 13B-05 | Return 503 when a required artifact is missing or fails verification | This is a server state, not a user input error. Responses omit local details |
| 13B-06 | Warn when floors fall outside 0.1–12 and require review | The locked range check omits floors. The bounds come from saved [development data](../phase03/numeric_summary.csv). Estimates and intervals do not change |
| 13B-07 | Made test manifest checks work across platforms | Windows paths and line endings hid the checks' real results |
| 13B-08 | Added `requirements-dev.txt` | Test setup was incomplete |
| 13B-18 | Convert Windows paths in saved ensembles before opening models | The Phase 08 replay failed on macOS. The model hash check is unchanged |
| 13B-19 | Use `curl` on macOS/Linux and portable paths in new source records | The download command worked only on Windows |
| 13B-20 | Read Windows paths and line endings in the Phase 07 verifier | Verification failed on macOS/Linux |
| 13B-21 | Return an empty response for `/favicon.ico` | The browser logged a 404. The design is unchanged |

The floor warning is in the shared API, batch and Streamlit adapter. Direct calls to the hash-bound Phase 11 serving code keep their original warnings. Moving the warning there would require a new support binding.

No test was skipped or removed. One new equality check uses a relative tolerance of 1e-12 after a difference of about 4e-10 USD was seen. The [pre-fix test log](regressions_before_fix.txt) records 21 failures out of 24. Two of those were side effects of the cache defect.
