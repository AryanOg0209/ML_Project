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
  Phase 01 completed live feasibility and pilot joins on NYC DOF Sales (2024 Staten Island pilot: 7,664 sales, 6,089 1–3 family dwellings, $>\$10\text{k}$ arm's length) and NYC DCP PLUTO parcels (85 raw columns). Confirmed BBL 10-digit join execution with DuckDB 2.0.1. NYC route selected under DEC-006 to acquire ~180,000 cleaned 1–3 family sales across 2019–2024.
- **Owner:** Implementation Agent
- **Status:** IN_PROGRESS (Route approved, data acquisition scheduled for Phase 02)
- **Required User Action:**
  None. Automated HTTP downloads of NYC DOF annualized spreadsheets and PLUTO CSV will execute in Phase 02. If any network timeout occurs, exact files and directories will be provided.
