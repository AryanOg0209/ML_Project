# CasaCast AI handoff

## Current state

Phase 02B is **BLOCKED**. [PROJECT_STATE.json](PROJECT_STATE.json) is the phase ledger. The [implementation masterplan](IMPLEMENTATION_MASTERPLAN.md), [prediction contract](PREDICTION_CONTRACT.md), [decisions](DECISIONS.md) and [blockers](BLOCKERS.md) define the project's rules. Checkpoints e917fc0 and 2e35fa0 are historical. This handoff records the current work in progress.

The latest pass restored all nine PLUTO ZIPs, independently replayed 129,760 historical matches and 128,815 complete-core rows with zero future matches. The exact 365-day case leaves 100,898 six-field rows before cleaning, and the field-specific sensitivity leaves 107,007. The historical roster and remaining feature feasibility work are recorded separately. [Replay evidence and commands](../reports/phase02b/REPLAY_VERIFICATION.md)

The original Ames predictor remains the legacy demo. The NYC project targets sale prices for single-, two- and three-family dwellings. The four frozen roles are 2019–2021 training, 2022 validation, 2023 calibration and 2024 final evaluation. Phase 03, final training and holdout evaluation require instructions from the project owner.

## Why Phase 02B exists

Phase 02 joined historical sales by BBL to contemporary PLUTO 26v3. It exposed 254,418 of 345,121 development transactions to a future snapshot. Treat that dataset and its old metrics as provisional audit material. The current work matches using the latest evidenced release available at the prediction cutoff and leaves unmatched parcels unmatched. The Change File is evidence of specific corrections and cannot reconstruct full historical parcel states.

## Latest verified results

- Nine reviewed releases matched 129,760 of 130,012 preliminary candidates across all four roles. Zero selected snapshots postdated the sale cutoff.
- 128,815 matched rows had the six checked core fields before a freshness policy or Phase 03 cleaning. This is a provisional count.
- Development matched 92,694 of 92,796 candidates. Median 2022 age fell from 1,032 to 215 days. A 365-day cutoff retained 89,476 development rows and remains a diagnostic.
- The NYC registry audits 69 candidates. 35 are conditional, 16 pending, 9 forbidden and 9 redundant. The 50-feature gate remains open. Mortgage rates remain excluded pending complete publication and vintage evidence.
- Calibration and final features and targets have separate stores. Ordinary NYC loaders accept only train and validation. The restricted historical check reads held-out features and exports aggregate counts. The same OS user can still open legacy files directly.
- The prior nine-release development Parquet reproduced byte for byte. That checkout passed 46 tests and 15 subtests in 8.55 seconds. The current run is recorded separately. [Final verification](../reports/phase02b/FINAL_VERIFICATION.md)

## Where to resume

1. The nine checksummed ZIPs are in the ignored historical data directory. Use an isolated run directory for replay. Continue investigating a substantiated 2023 refresh and early-2024 coverage before PLUTO 24v2 becomes available. [Archive inventory](../reports/phase02b/verified_historical_manifest.csv) · [Future refreshes](../reports/phase02b/MANUAL_DOWNLOAD_REQUIRED.md)
2. Read [access and mortgage audit](../reports/phase02b/ACCESS_AND_MACRO.md) before any calibration or final operation. Keep release-age policy development-only. Restricted output can contain counts and integrity results.
3. Profile the historical development fields and complete the dated Census and geography joins. Preserve the 100,000-record and 50-meaningful-feature gates. [Feature review](../reports/phase02b/feature_eligibility_verification.csv) · [Feature feasibility](../reports/phase02b/FEATURE_FEASIBILITY.md)

## Local reproduction

Run from the repository root using the project virtual environment. A fresh clone contains code, evidence and aggregate reports. NYC raw downloads, processed Parquets, restricted labels and normalized caches live in ignored paths. Tests that exercise prior real data require those artifacts locally. Synthetic tests can run independently through the three new Phase 02B test files.

The checked-in JSON can be used as-is for an isolated replay of the restored baseline. If a fresh checkout lacks the ZIPs, recover the exact payloads from the recorded publisher or archival paths. Validate additional releases in a separate reviewed manifest. [Reviewed archive manifest](../reports/phase02b/validated_local_archives.json)

```powershell
.venv/Scripts/python.exe -m pytest tests/test_phase02b.py tests/test_pluto_archive.py tests/test_nyc_access.py -q
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m src.pluto_archive --manifest reports/phase02b/validated_local_archives.json --restricted-inventory --run-dir data/processed/nyc/phase02b/independent_replay
.venv/Scripts/python.exe -m src.pluto_comparison --run-dir data/processed/nyc/phase02b/independent_replay
```

The archive command validates and caches inputs, then writes a price-free development audit Parquet. The separate restricted steps are documented in the access audit. Confirm launch-time paths, Git state and the current phase ledger before making changes.
