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

## Phase 02B blocker disposition

Archive restoration, point-in-time replay and the record and feature feasibility checks passed. The six-year cohort has 107,007 records with freshness-qualified core fields before cleaning. Dated Census joins support the count of meaningful features needed for the feasibility gate. The shared OS account limitation remains explicit. [Compliance matrix](../reports/phase02b/COMPLIANCE_PREPARATION.md) · [Access audit](../reports/phase02b/ACCESS_AND_MACRO.md)

## Open requirements for subsequent phases

- Obtain the project owner's explicit authorization before Phase 03. Formal dataset compliance still requires deed-level deduplication and eligibility, cleaning, fold-safe preprocessing, and a final count of distinct model inputs against the cleaned cohort.
- Fresher PLUTO data for 2023 and early 2024 would reduce stale dynamic fields. The reviewed archives and source-age mask support the present feasibility result. The exact publisher and archive gaps remain documented if recovery becomes necessary. [Source probes](../reports/phase02b/final_source_probes.csv) · [Archive recovery paths](../reports/phase02b/MANUAL_DOWNLOAD_REQUIRED.md)
- The 2018 extension is a contingency. Moving past the December pilot requires a publication-verified predecessor release and deduplication across years.
- Operating-system isolation requires a separate account or access-controlled vault if the project owner adopts that protection requirement. The application currently confines restricted access to feature-only operational checks and aggregate output.

## Phase 03 status

The record and feature minimums passed. Remaining data limitations include nonuniform 2019 and 2024 source freshness, lack of reliable deed-level distress labels, mortgage vintage availability, and OS-level access for shared accounts. These are documented limitations of the verified scope. Phase 04 awaits explicit authorization.

## Phase 04 status

The split gate passed. Data limitations include conservative BBL grouping, incomplete lineage for renamed parcels, sparse Manhattan evaluation and nonuniform 2019 source coverage. Historical price references need verified publication timestamps before implementation. Phase 05 awaits explicit authorization.

## Phase 07 status

Phase 07 passed its mandatory gate with zero unresolved blockers (`675/675` tuning trials, `0` failed trials, `protected_targets_opened = false`). Tracked risks carried into Phase 08: (1) systematic negative median dollar bias (`67.3%` underprediction for `gbm` on 2022) attributable to temporal market drift prior to Phase 11 calibration; (2) unclipped linear Box-Cox sensitivity to anomalous PLUTO covariates in `ridge`/`pca_ridge` unless bounded or diluted in log-space combinations; (3) `forest` train-to-validation RMSLE gap (`+0.123`) and `8.44 MB` artifact size.

## Phase 08 status

Phase 08 passed its ensemble search, statistical comparison, end-to-end parity, and automated test gates with zero unresolved blockers (`198 passed, 15 subtests passed`, `protected_targets_opened = false`). Tracked limitations carried forward: (1) `huber_log_stack_top5` reduces aggregate 2022 dollar bias (`-$100,871 -> -$56,480`) and excels on upper tiers (`Q5` RMSLE `0.3074`), yet still exhibits residual underprediction (`59.6%` overall on 2022) and slight `Q1` trade-off (`1.0993` vs `1.0794` `single_gbm`), requiring formal temporal/regime calibration in Phase 11; (2) constituent `forest` contributes `8.05 MB` (`8.61 MB` total constituent+stacker footprint) vs `0.53 MB` for `boost4` (`0.433779–0.433961` RMSLE), remaining reversible if tighter deployment footprint is prioritized; (3) inter-model spread remains an uncalibrated dispersion signal until Phase 11 conformal calibration.

## Phase 09 status

Phase 09 (Analyses A, B, and E) passed with zero unresolved blockers (`202 passed, 15 subtests passed`, `protected_targets_opened = false`). Tracked limitations carried into Phase 10 and Phase 11: (1) global RMSLE (`0.4319`) is disproportionately inflated by `bottom_1pct` (`3.098` RMSLE on `$10k–$20k` transfers lacking verified DOF distress labels) vs typical `mid_80pct` market performance (`0.1934` RMSLE, `10.59%` MdAPE); (2) luxury `$2M+` properties still exhibit `-$665.5k` median underprediction bias; (3) upstream PLUTO geometry errors (e.g., `18V1–24v4` `lotfront = 9170.17`, corrected to `63.0` only in `26v3`) motivate explicit runtime geometry-ratio OOD guards in Phase 10/11; (4) high ACS temporal drift (`tract_median_gross_rent` `2019->2022` `PSI = 0.3354`) warrants Phase 10 robustness/drift screening.

## Phase 10 status

Phase 10 (Analyses C, D, and F) passed its mandatory efficiency, learning-curve, perturbation/OOD robustness, and multi-stage interpretability gates (`protected_targets_opened = false`). Tracked limitations carried into Phase 11: (1) provisional `huber_log_stack_top5` remains `8.61 MB` (`68.2 ms` p50 warm 1-row) primarily due to constituent `forest` (`8.05 MB`), whereas forest-free `huber_log_stack_boost4` shrinks footprint `93.8%` to `0.53 MB` at `+0.00205` RMSLE — final selection locks in Phase 11; (2) Box-Cox linear `ridge` explodes to `2.5681` RMSLE (`R² = -182.9`) under `±20%` multiplicative feature noise even with training extrema caps, confirming it must stay excluded from linear-risk extrapolation paths; (3) recent-25% (`12,726`) models outperform full `50,906` history on several tree learners due to `2019–2021` price shift, requiring formal temporal/regime conformal calibration on `2023` data in Phase 11; (4) heuristic OOD screening (`4.84%` `2022` warned) does not guarantee detection of atypical transfer prices (`$10k–$20k`), reinforcing Phase 11 prediction intervals; (5) lower-rent `Q1–Q2` census tracts show higher relative RMSLE heterogeneity (`0.433–0.451` vs `Q4 0.410`). The project owner approved Phase 10 before Phase 11.

## Phase 11 follow-up

The Phase 11 intervals have uneven coverage across price and geographic groups. The 2023 Q4 full-mode interval covered 51.71% of sales above $2 million and none of the nine sales at or below $25,000. The latter is a small, abnormal group. The public comparable index has dated evidence for four boroughs and may have sparse support at later dates. [Coverage diagnostics](../reports/calibration_report.md) · [Comparable study](../reports/comparables_study.md)

The Phase 08 selected-forecast regression reconstructs its inputs and validates them against the published metrics when the original ignored Parquets are absent. [Independent replay](../reports/phase11/phase08_served_replay.json)

## Phase 12 limitations

Phase 12 opened the final targets after committing the frozen prediction receipt. Full-mode coverage was 49.44% for 621 sales above $2 million, 56.03% for 116 Manhattan sales and 0 of 34 for amounts at or below $25,000. The fixed time warning put every final observed-price comparison into review. Phase 13 exposes these limitations in the valuation and research views. [Final evaluation](../reports/final_evaluation.md)

## Phase 13 operating scope

Local serving requires the verified development Parquets and dated ACRIS reference, which live outside Git. Both modes use historical 2023–2024 inputs. Comparable retrieval depends on dated evidence and parcel identity, with no coverage for Staten Island in the reference. Phase 14 awaits authorization. [Web API](API_CONTRACT.md) · [UI verification](../reports/ui_test_report.md)

## Phase 13B: external data required

**Status: BLOCKED.** This checkout lacks `comparable_reference.parquet`, so predictions cannot start. Seventeen tests fail at missing external inputs. Restore the files from the verified project machine, check their hashes, then rerun the full suite. [Restoration manifest](../reports/phase13b/restoration_manifest.csv) · [Test report](../reports/phase13b/END_TO_END_TEST_REPORT.md)
