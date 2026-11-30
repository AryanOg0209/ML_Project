# CasaCast — Project Blockers & Dependency Ledger

This document tracks all active and resolved blockers across all project phases. A phase cannot be marked `COMPLETE` while any unresolved mandatory blockers remain for that phase.

---

### BLK-001: Legacy Primary Dataset (Ames Housing) Excluded by Official Brief
- **Detected Phase:** Phase 00 (Repository Audit)
- **Gate Impacted:** Phase 03 Dataset Minimum Gate (>= 100,000 records, >= 50 safe features)
- **Severity:** HIGH / RUBRIC CRITICAL
- **Exact Cause:**
  `Topic7_Real_Estate_Prices.pdf` explicitly bans Ames Housing as the primary dataset ("Toy datasets and small, commonly used benchmark datasets (for example, the Ames Housing dataset with roughly 1,500 rows, the Boston Housing dataset, or the King County file with roughly 21,000 rows) are not accepted as the primary dataset"). The current repository contains only `data/raw/AmesHousing.csv` (2,930 rows, 2,925 cleaned rows).
- **Attempted Actions:**
  Audited full repository. Created legacy namespace (`configs/ames_legacy.yaml`, `models/ames_legacy/`, `reports/ames_legacy/`) to preserve the working Ames prototype for comparative analysis, baseline benchmarking, and test suite verification.
- **Resolution Strategy:**
  Phase 01 completed live feasibility and pilot joins on NYC DOF Sales and PLUTO. Phase 02 executed complete source acquisition and point-in-time integration across all 5 boroughs (2019–2024), acquiring 499,775 raw transactions and 858,312 PLUTO tax lots. Confirmed 129,747 verified clean 1–3 family residential properties with market prices >= $10,000 and 1:1 PLUTO parcel matches, exceeding the 100,000 requirement.
- **Owner:** Implementation Agent
- **Status:** RESOLVED (Phase 02 Data Acquisition & Integration complete)
- **Required User Action:**
  None. Full dataset is acquired, standardized, and stored on disk. Final dataset compliance gate verification scheduled for Phase 03 cleaning and feature engineering.

---

### BLK-002: Pytest Recursive Directory Crawl on Large Data Trees
- **Detected Phase:** Phase 02
- **Gate Impacted:** Automated regression test execution speed
- **Severity:** MEDIUM
- **Exact Cause:**
  Lack of `pytest.ini` caused pytest to recursively traverse `data/raw/` and `data/processed/` (containing hundreds of thousands of files and 334 MB CSV) during test collection on Windows OneDrive storage, causing timeouts.
- **Resolution Strategy:**
  Created `pytest.ini` configured with `testpaths = tests`, `pythonpath = .`, and `norecursedirs = data models reports scratch configs docs .venv .git`. Full test collection and execution now completes in ~17 seconds across 26 tests and 15 subtests.
- **Status:** RESOLVED
- **Required User Action:** None.

---

### Phase 02 checkpoint summary

The earlier Phase 02 sign-off was reopened by the historical availability audit. The Phase 02B ledger and final checklist record the current blockers.

## Phase 02B active blockers

Verified PLUTO download and public availability coverage for 2019–2024, including a predecessor for early 2019, are required. The discovered 20v7 CSV URL returns HTTP 403 from this environment. Its GitHub notes timestamp does not independently establish when the dataset bytes were public. See reports/phase02b/AUDIT.md for exact source and manual steps. Historical comparison, coverage, meaningful feature and record gates remain open. Further gates include mortgage vintages and restricted label storage.

Phase 02B follow-up measured 130,012 frozen-screen candidates across all six partitions through a restricted aggregate. This count did not require model-development access to held-out prices. Verified eligible counts still require historical matching. Manual archive intake is documented in reports/phase02b/MANUAL_DOWNLOAD_REQUIRED.md.

The audit confirmed the previously published pilot values directly from the persisted output. Expanded archive validation and development freshness checks remain in progress. The critical acquisition gaps are an appropriate 2023 release and early-2024 coverage. The archive index returned no payload captures for the official 22v3, 23v1, 23v2 and 23v3.1 ZIP URLs tried. The 2024 targets are stored separately by the restricted command, with a shared-OS-account limitation documented. Formal record and feature compliance remain pending Phase 03.

## Current actions for Phase 02B

- Archive restoration and the nine-release historical replay passed. The recovered files reside in `data/raw/nyc/pluto/historical/` and match all recorded SHA-256 digests. Training, validation, calibration and final years retain their frozen roles. [Replay evidence](../reports/phase02b/REPLAY_VERIFICATION.md)
- Request an original citywide 2023 and early-2024 refresh from NYC Planning where feasible. Ten publisher CSV or unclipped geodatabase URLs returned 404 and the Wayback probes returned no exact captures. Use the measured age sensitivities and field-level availability discipline in the interim. An arbitrary 365-day cutoff is insufficient as a release gate. [Probes](../reports/phase02b/final_source_probes.csv) · [Manual download list](../reports/phase02b/MANUAL_DOWNLOAD_REQUIRED.md)
- Complete the historical development-cohort feature audit and dated external joins. The 59-candidate roster demonstrates which sources can contribute, and 15 candidates have measured Census source profiles. The modelling count remains open. Mortgage stays excluded. [Feature feasibility](../reports/phase02b/FEATURE_FEASIBILITY.md)

Application-level holdout checks passed. Assign a separate account and access-controlled vault if operating-system isolation becomes a project requirement. The current shared-account limitation is documented. [Access audit](../reports/phase02b/ACCESS_AND_MACRO.md)
