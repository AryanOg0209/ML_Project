# CasaCast — Project Architecture & Engineering Decision Log

This log records every architectural, statistical, and operational decision made in the CasaCast project. No decision is made without a clear problem context, theoretical and empirical rationale, and explicit trade-off assessment.

---

### DEC-001: Legacy Namespace Isolation for Ames Housing Prototype
- **Date:** 2026-11-29
- **Status:** APPROVED & IMPLEMENTED
- **Context:**
  The repository contains a fully working machine learning pipeline and web application built on the Ames Housing dataset (2,930 rows, ~80 features). However, the authoritative project brief (`Topic7_Real_Estate_Prices.pdf`) explicitly prohibits Ames Housing as the primary dataset ("Toy datasets and small, commonly used benchmark datasets (for example, the Ames Housing dataset with roughly 1,500 rows, the Boston Housing dataset, or the King County file with roughly 21,000 rows) are not accepted as the primary dataset").
- **Decision:**
  Create an isolated legacy namespace (`configs/ames_legacy.yaml`, `models/ames_legacy/`, `reports/ames_legacy/`) preserving the exact models, metadata, and reports from the initial prototype. The legacy pipeline will remain available for smoke testing, baseline reproduction, and comparative analysis, but will not be presented as the primary deliverable for grading.
- **Rationale:**
  Preserving the existing working prototype prevents regression and loss of functioning assets while strictly honoring the non-negotiable requirements of the grading rubric.
- **Consequences:**
  New dataset implementations (NYC/UK) will have dedicated namespaces (`configs/nyc.yaml`, etc.), preventing any cross-contamination or accidental loading of Ames models in production.

---

### DEC-002: Primacy of Topic 7 Project Brief over Legacy Onboarding Guide
- **Date:** 2026-11-29
- **Status:** APPROVED
- **Context:**
  The `ONBOARDING_GUIDE.md` describes the Ames implementation as "Fully Verified & Tested" and claims 100% completion of the project rubric using Ames Housing. The official project brief (`Topic7_Real_Estate_Prices.pdf`) sets strict non-negotiable requirements: >=100,000 records, >=50 features, chronological splits, explicit simple baselines, MdAPE metric, tail quantile error, and price anomaly detection.
- **Decision:**
  `Topic7_Real_Estate_Prices.pdf` is authoritative over all claims in `ONBOARDING_GUIDE.md`. `CasaCast_Implementation_Masterplan.md` operationalizes the brief into 15 reproducible phases (Phase 00 to Phase 14).
- **Rationale:**
  Rubric compliance determines the final project grade (20/20 marks). An Ames-based submission would face catastrophic rubric failure at the dataset gate.
- **Consequences:**
  Every requirement in the brief must be tracked in `docs/REQUIREMENTS_TRACEABILITY.csv` and verified with programmatic tests.

---

### DEC-003: Systematic Holdout Integrity and Sealed Test Protocol
- **Date:** 2026-11-29
- **Status:** APPROVED
- **Context:**
  Audit of the existing codebase revealed that the 20% test partition (`X_te`, `y_te`) was evaluated in `train.py`, feature ablation (`analysis_ablation.py`), PCA/t-SNE visualization (`analysis_viz.py`), permutation importance & SHAP (`analysis_interpret.py`), and test residuals were used to define the 80% prediction interval in `src/inference.py`.
- **Decision:**
  Under the masterplan, the final test partition must remain strictly `SEALED` until Phase 12. Model selection, hyperparameter tuning, feature ablation, SHAP explainability, and error analyses must use development cross-validation and development validation sets only. Calibration of prediction intervals must use an independent chronological calibration block.
- **Rationale:**
  Re-using held-out test data across multiple exploratory studies and calibration violates the fundamental principle of statistical holdout integrity, leading to optimistic performance estimates and potential selection bias.
- **Consequences:**
  Phase 04 will design an immutable 3-way partition: Training (~60%), Validation/Selection (~10%), Calibration (~10%), and Sealed Final Test (~20%).

---

### DEC-004: Tooling and Test Harness Standardization
- **Date:** 2026-11-29
- **Status:** APPROVED & IMPLEMENTED
- **Context:**
  The project environment runs Python 3.13.14 on Windows 11. `pytest` was missing from `.venv`, though `unittest` test suites existed in `tests/test_pipeline.py`.
- **Decision:**
  Install `pytest` (v9.2.0) using `uv` into `.venv`. Standardize all regression and verification tests to run via `pytest -q` or `python -m unittest discover tests`.
- **Rationale:**
  Ensures standard, reproducible regression testing across all platforms without requiring external dependencies outside the virtual environment.
- **Consequences:**
  Unit tests and cross-phase invariant checks can be automated and tracked in persistent state.

---

### DEC-005: Unified CLI Contract and Structured Logging
- **Date:** 2026-11-29
- **Status:** APPROVED & IMPLEMENTED
- **Context:**
  Masterplan Section 4 and Section 5 require a unified CLI interface (`python -m src.cli <command> --config <path>`) with support for `--dry-run`, `--resume`, and `--profile`.
- **Decision:**
  Implement `src/cli.py` exposing unified entrypoints for repository audit, smoke pipeline, dataset pilots, feature registry checks, training, and verification.
- **Rationale:**
  Provides a single programmatic control plane for all phases, ensuring auditability and reproducible execution logs.
- **Consequences:**
  All phase tasks can be invoked uniformly from scripts, tests, or interactive shells.

---

### DEC-006: Selection of NYC DOF Sales and DCP PLUTO over UK Land Registry
- **Date:** 2026-11-29
- **Status:** APPROVED & RATIFIED (Phase 01)
- **Context:**
  Topic 7 rubric mandates a dataset with $\ge 100,000$ records and $50+$ features, excluding Ames Housing. Two primary routes were evaluated: NYC Department of Finance (DOF) Annualized Sales joined with NYC Department of City Planning (DCP) PLUTO tax-lot characteristics, versus UK HM Land Registry (HMLR) Price Paid Data joined with Domestic Energy Performance Certificates (EPC).
- **Decision:**
  Select **New York City (DOF Sales + DCP PLUTO)** as the primary dataset. Retain UK HMLR as a documented secondary fallback.
- **Rationale:**
  1. *Join Key Reliability:* NYC provides an exact, statutory 10-digit parcel identifier (Borough-Block-Lot / BBL) with $>90\%$ join success on parcel sales. In contrast, the UK route requires fuzzy text address matching between PPD and EPC, resulting in 40%–50% attrition and ambiguous matches.
  2. *Feature Richness:* NYC PLUTO provides 80+ parcel attributes (lot dimensions, building areas, zoning capacities, structural age, coordinates), directly yielding 65+ safe features. UK Price Paid has only 3 physical attributes, and EPC provides ~20, requiring extensive external scraping to reach 50 features.
  3. *Open Licensing:* NYC DOF and PLUTO are public domain open data with direct HTTP downloads and no login barriers. In contrast, UK Domestic EPC bulk data explicitly requires `GOV.UK One Login` authentication.
  4. *Memory Constraints:* NYC 6-year sales + PLUTO fits within ~300 MB Parquet and executes in DuckDB with an enforced `max_memory='2GB'` cap, fitting safely within the machine's 3 GB available RAM. National UK EPC CSV exceeds 15 GB uncompressed, creating severe OOM risks.
- **Consequences:**
  Phase 02 will acquire NYC DOF annualized sales (2019–2024) across all five boroughs, NYC DCP PLUTO parcel records, and FRED 30-year mortgage rates.

