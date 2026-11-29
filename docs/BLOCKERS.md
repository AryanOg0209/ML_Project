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
  Execute Phase 01 (Dataset Selection & Feasibility) to pilot public transaction registries (NYC Department of Finance Annualized Sales 2010–2024 joined with NYC DCP PLUTO tax-lot characteristics, or UK HM Land Registry Price Paid Data joined with EPC). Ingest real data to satisfy the >=100,000 rows and >=50 features requirement.
- **Owner:** Implementation Agent / User
- **Status:** OPEN (Scheduled for Phase 01 resolution)
- **Required User Action:**
  None for Phase 00. When Phase 01 begins, the agent will test automated downloads of NYC DOF/PLUTO public data. If network access or provider gating requires manual download, the agent will provide exact URLs and target paths.
