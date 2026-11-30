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

---

### DEC-007: Standardized 10-Digit BBL Construction & Invariant Validation
- **Date:** 2026-11-30
- **Status:** APPROVED & IMPLEMENTED (Phase 02)
- **Context:**
  NYC municipal parcels are identified by Borough (1 digit), Block (up to 5 digits), and Lot (up to 4 digits). In raw DOF sales files, Block and Lot are integers without leading zeros. In PLUTO, BBL is formatted as a 10-digit bigint or string. Joining requires strict standardisation.
- **Decision:**
  Construct BBL via `f"{int(borough)}{int(block):05d}{int(lot):04d}"`. Enforce validation: Borough $\in \{1..5\}$, Block $\in [1, 99999]$, Lot $\in [1, 9999]$. Reject or flag malformed identifiers.
- **Rationale:**
  Ensures zero missing-zero mismatch errors (e.g. Block 12, Lot 5 becomes `1000120005`, not `1125`).
- **Consequences:**
  Eliminates join key drift across all 499,775 transactions and 858,312 PLUTO parcels.

---

### DEC-008: Condominium Living Area Isolation Policy
- **Date:** 2026-11-30
- **Status:** APPROVED & IMPLEMENTED (Phase 02)
- **Context:**
  Condominium units in NYC have unit billing lots (`LOT >= 1001`) that map to multi-unit buildings. In PLUTO, `bldgarea` and `lotarea` represent the *entire building* (e.g. 250,000 sq ft for a 40-story tower). Directly assigning PLUTO `bldgarea` to an individual apartment sale creates massive error (a 750 sq ft 1-bedroom condo receiving a 250,000 sq ft area).
- **Decision:**
  For all condominium units (`is_condo == True`):
  1. `effective_living_area` is derived strictly from the DOF transaction record's `gross_square_feet` (unit interior area).
  2. `effective_lot_area` is set to `NULL` (condo owners hold undivided fractional interests in common elements).
  3. Report condo join coverage separately from 1–3 family properties.
- **Rationale:**
  Prevents severe structural area leakage and distortion of price-per-square-foot metrics.
- **Consequences:**
  Preserves econometric validity of unit-level hedonic pricing across high-density residential properties.

---

### DEC-009: Backward ASOF Point-in-Time Macro Join Window
- **Date:** 2026-11-30
- **Status:** APPROVED & IMPLEMENTED (Phase 02)
- **Context:**
  Freddie Mac PMMS 30-year fixed mortgage rates (`MORTGAGE30US`) are surveyed weekly (Monday–Wednesday) and published Thursdays at ~12:00 PM Eastern. Using contemporary or future rates violates point-in-time constraints.
- **Decision:**
  Join mortgage rates to transactions strictly via a backward ASOF window where `survey_date <= sale_date`, selecting the most recent observation prior to or on the transaction date.
- **Rationale:**
  Guarantees 0.0% macroeconomic lookahead leakage across the entire 2019–2024 horizon.
- **Consequences:**
  Verified by automated assertion in `tests/test_phase02_integration.py`.

---

### DEC-010: Core Residential Hedonic Scope (1–3 Family Parcels as Primary Baseline)
- **Date:** 2026-11-30
- **Status:** APPROVED & IMPLEMENTED (Phase 02)
- **Context:**
  Phase 02 empirical join analysis revealed that 1–3 family properties achieve 99.54% empirical PLUTO join coverage (228,985 matched out of 230,033), yielding 129,747 verified market sales ($>=\$10,000$). Condos have a 1.08% direct BBL match rate due to billing lot vs base lot distinctions.
- **Decision:**
  Authorize the **129,747 verified clean 1–3 family residential properties** as the core authoritative population for CasaCast hedonic modeling. Condominiums with valid unit living areas form a secondary evaluation cohort.
- **Rationale:**
  129,747 verified 1–3 family properties cleanly surpasses the 100,000-sample requirement with 99.54% parcel match precision, 1:1 parcel geometry, and zero area ambiguity.
- **Consequences:**
  Guarantees robust, uncompromised model training while fulfilling the project specification.


## Phase 02B decisions

- Supersede the Phase 02 point-in-time and transaction-status claims. Quarantine the contemporary integration for audit and prohibit use for training.
- Set the date-only prediction cutoff to midnight in New York. Select the latest evidenced public release at or before that instant. Leave missing historical BBLs unmatched and reject duplicated parcel keys.
- Use DOF categories 01–03 with condo and cooperative exclusions for the development inventory. Keep the price heuristic and deed status separate.
- Reopen the historical record and feature gates. Preserve the original chronological evaluation years.

## Phase 02B acquisition follow-up decisions

- Count all six partitions for the 100,000-record gate under frozen rules. Export only annual aggregate counts when screened labels belong to calibration or final evaluation.
- Require a dated publisher listing or archived binary evidence tied to the exact dataset, with distinct source reference dates. Require SHA-256 and schema validation before accepting local archives for matching.
- Evaluate PLUTO-independent and UK routes as contingency options. The NYC historical contract remains active.

## Phase 02B historical coverage verification decisions

- The four logical dataset roles remain training (2019–2021), validation (2022), calibration (2023) and final evaluation (2024). Operational year-level counts do not create modelling partitions.
- Historical snapshot-age thresholds are development diagnostics. Keep the age field as audit metadata. Freeze a freshness policy only after measuring strata and eligible retention with a defensible source inventory.
- Preserve separate calibration and final feature/target artifacts under the ignored restricted root. Ordinary development can open training and validation only. Direct filesystem access under the same OS account remains outside this boundary.
- Exclude mortgage rates pending complete reviewed release and revision timestamps. Keep the boundary-tested vintage selector independent of the modelling input.
- Phase 04 may run a controlled historical-versus-contemporary leakage experiment on development data. The contaminated arm cannot select a final model or provide production training features.

## Phase 02B final blocker decisions

- Keep exact matches to evidenced pre-cutoff snapshots in the preliminary inventory. Use 180-, 365- and 730-day ages for sensitivity analysis, and mask unsupported time-sensitive fields. A 365-day cap retains an estimated 100,571–101,032 records with all six core fields before cleaning and disproportionately affects calibration and final evaluation. [Retention and rationale](../reports/phase02b/FINAL_VERIFICATION.md)
- Continue to exclude mortgage rates. A verified single-day ALFRED sample resolves the 2022 Thanksgiving-week example, while historical release and revision coverage across all years remains unverified. For other date-only sources use the next New York midnight when release time is unavailable. [Availability audit](../reports/phase02b/ACCESS_AND_MACRO.md)
- Keep 2019–2021 training, 2022 validation, 2023 calibration and 2024 final evaluation. An extension needs its own publication-verified parcel predecessor, frozen screen and deduplication audit. [Earlier-year evidence](../reports/phase02b/earlier_training_feasibility.csv)
- Qualify each candidate on dated provenance, distinct meaning, transaction coverage and variation before counting it. Defer learned neighbourhood features to fold-safe development with verifiable recording and publication lags. [Feature feasibility](../reports/phase02b/FEATURE_FEASIBILITY.md)

## Independent Phase 02B replay decisions

- Retain the verified match cohort for feature-level investigation. The exact 365-day cap leaves only 898 complete-core rows of margin before cleaning. The field-specific 730-day sensitivity retains all matched records with 7,007 rows of complete-core margin under the masked view. Keep the age policy as a development experiment. [Exact policy counts](../reports/phase02b/REPLAY_VERIFICATION.md)
- Use the restored raw ZIPs and the recorded public availability bounds. Keep the 2026 snapshot confined to the change diagnostic. [Archive provenance](../reports/phase02b/validated_local_archives.json)
- Verify earlier Census vintages and archive-derived coverage for the five priority geography features before counting 50. The December 2022 ACS window measures the available later vintage and cannot establish earlier-period coverage. [Roster](../reports/phase02b/replayed_feature_roster.csv)

## Phase 02B compliance preparation decisions

- Preserve the nine-release replay at local checkpoint `e7eecaf`. Use the verified historical cohort and its label-free aggregate checks as the feasibility baseline.
- Keep 730 days as the documented field-specific test for dynamic building and zoning fields. Development counts were identical at 540, 730 and 1,095 days. Retain records with unavailable source-group dates as audited candidates and treat affected values as missing under this test. The formal cleaning policy and final eligible total require Phase 03.
- Qualify features using measured coverage and variation on the matched development cohort and the freshness-qualified development subset. Use feature-only aggregate coverage for restricted periods and fix the candidate rules using development data. Require source lineage, distinct interpretation and feasible inference. [Compliance evidence](../reports/phase02b/COMPLIANCE_PREPARATION.md)
- Use the latest already released edition from the pinned 2017–2021 ACS set compatible with a parcel's native historical tract. Leave unresolved tracts or estimates missing. Preserve valid archived coordinates, using the documented State Plane transformation where available. Defer modern GIS sources and learned sales aggregates until their timing and serving conditions are established. [Feature availability contract](../reports/phase02b/feature_availability_contract.csv)
- Keep Phase 03 awaiting explicit authorization. Cleaning, final feature selection, model development and holdout evaluation remain subsequent work.

## Phase 03 cleaning policy

Apply the frozen DOF candidate screen and source-group freshness policy. Preserve genuine repeat sales and investigate ambiguous same-BBL, date and price tuples as possible duplicate representations. Keep nonessential nulls and valid extremes. Apply row-wise transformations with explicit dependencies and no fitted preprocessing. Use the 100,000-record and 50-feature requirements as distinct dataset-level gates.

## Phase 04 validation decisions

Chronological unseen-parcel evaluation remains primary. Reserve later parcel properties and purge earlier overlap without moving calendar roles. Use the five expanding windows for tuning and keep the 2022 block for model selection. Reserve random, price-stratified, spatial block and borough splits for explicitly named diagnostics. Preserve 2024 test membership. The 2019 source-coverage break and known-property scenario have separate registered development sensitivities. Compare predictive results only in the authorized modelling phases.

## Phase 07 nine-model, PCA and numerical-stability decisions

- Keep all nine models on the frozen Phase 05 common-input preprocessing contract (`pca = off`) as the primary Stage 1 benchmark. PCA projection (`0.90`, `0.95`, `0.99`) degraded pooled OOF RMSLE across every tested family (`ridge`, `tree`, `lightgbm`).
- Select `gbm` (`loss='absolute_error'`, trial 11) as the Phase 07 single-model benchmark leader (`0.393850` OOF RMSLE, `0.435374` independent 2022 RMSLE), leading all nine models and all six Phase 06 baselines with 95% week-block bootstrap intervals strictly below `0`.
- Record the mathematical root cause of Box-Cox linear explosion: extreme unclipped PLUTO continuous inputs (e.g., `lotfront = 9170.17` vs `472.08` train max) amplify through `(1 + lambda * z)^(1 / lambda)` (`$119.86B` uncapped / `$75.13B` LSQR). Bounding continuous inputs strictly to training extrema (`[train_min, train_max]`) prior to linear prediction eliminates `>$100M` blowups without arbitrary output capping, whereas tree learners are structurally immune via axis-aligned split thresholds.
- Carry all nine registered candidates forward unchanged to Phase 08 to evaluate cross-model ensembles, subset search, regularized/constrained stacking, and observable Mixture-of-Experts routing (motivated by Q1 vs Q5 regime reversals between `gbm` and `adaboost`/`xgboost`/`forest`).
- Keep `2023` calibration and `2024` final-test targets strictly sealed until their authorized phases.

## Phase 08 cross-model ensemble and selection decisions

- Combine and evaluate models strictly on verified `2019–2021` out-of-fold predictions (`nested_oof` across folds `2..5` for learnable meta-learners) and score once on frozen `2022` development validation (`protected_targets_opened = false`), making no global-optimality claim across unevaluated combination spaces.
- Select **`huber_log_stack_top5`** (`gbm`, `xgboost`, `lightgbm`, `forest`, `catboost` combined in `log1p` space via `HuberRegressor`, weights `0.5633, 0.0864, -0.0110, 0.3347, 0.0456`, intercept `-0.1950`) as the Phase 08 champion: it achieved both lowest independent 2022 RMSLE (`0.431915` vs `single_gbm` `0.435374`; paired CI `[-0.004783, -0.002214]`) and lower nested OOF RMSLE (`0.377767` vs `0.381265`; paired CI `[-0.004363, -0.002726]`), improved 2022 `R²` (`0.6809` vs `0.6406`) and RMSE (`$708,705` vs `$752,077`), and excluded linear `ridge`/`pca_ridge` to avoid unbounded Box-Cox covariate outlier sensitivity while outperforming lightweight `boost4` stackers by `> near_tie_rmsle = 0.001`.
- Treat affine Huber log stacking slope (`1.0191`) + negative intercept (`-0.1950`) as empirical evidence that pure convex simplex blends (`sum w = 1`, `intercept = 0`) cannot correct tree mean-reversion shrinkage on high-tier (`Q5`) properties, while preserving residual segment bias (`Q1` overprediction vs `Q5` underprediction) and market drift calibration strictly for Phase 11 on calibration data.
- Treat `boost4`/`top5` cross-model log prediction spread (`Spearman r = 0.1571` vs `|log_error|`) strictly as an uncalibrated difficulty/dispersion indicator rather than calibrated prediction intervals until Phase 11 conformal estimation.

## Phase 09 feature ablation, visualization and error analysis decisions

- **Masterplan Phase Alignment**: Clarified per [`IMPLEMENTATION_MASTERPLAN.md`](IMPLEMENTATION_MASTERPLAN.md) (§§14–16) that Phase 09 covers Analyses A, B, and E (ablation/selection, visualization, and error/provenance diagnosis), Phase 10 covers Analyses C, D, and F, and post-hoc/conformal calibration begins exclusively in **Phase 11**. Keep `2023` calibration and `2024` final-test labels sealed through Phases 09–10.
- **Legacy Ames Test Isolation Cleanup**: Updated `tests/test_pipeline.py` to read legacy Ames benchmark CSVs (`ablation_groups.csv`, `ablation_topk.csv`, `test_predictions.csv`) from `reports/ames_legacy/` (established in `DEC-001`) so canonical NYC deliverables cleanly populate `reports/` without breaking legacy regression verification.
- **Upstream `lotfront = 9170.17` Root Cause & Safeguards**: Confirmed `9170.17` originated verbatim in NYC DCP historical PLUTO archives (`18V1` through `24v4`), was omitted from `pluto_change_file.csv`, and was corrected to `63.0 ft` only in `pluto_latest.csv` (`26v3`). Retained historical integrity on development artifacts while documenting why output ceilings (`$87.4M`) and min/max bounds (`$1.66M`) leave residual linear distortion compared to geometry-consistency masking (`lotfront * lotdepth / lotarea` outside `[0.2, 5.0]`), and carried OOD/geometry screening into Phase 10/11.
- **Provisional Stacker & Feature/History Insights**: Retained `huber_log_stack_top5` strictly as a **provisional development winner** pending Phase 10 checks. Documented that (1) its `-0.0110` LightGBM slope is multicollinearity variance around zero (`VIF = 53.05`, `r = 0.9871`, 63% bootstrap negative rate; dropping LightGBM leaves 2022 RMSLE identical at `0.431908`), (2) retaining `2019` significantly helps `huber_log_stack_top5` (`-0.00329` RMSLE) by preserving Fold 1 (`9,593` OOF meta rows), and (3) dropping the 29 ACS covariates (`tract_median_gross_rent` `PSI = 0.3354`) improves stacked 2022 RMSLE (`0.430493`, `R² 0.6991`) — logged as a diagnostic hypothesis without unlocking or modifying the frozen Phase 08 recipe prior to Phase 10/11.

## Phase 10 efficiency, robustness & interpretability decisions

- **Programmatic Pareto & Deployment Trade-Off**: Measured all `13` candidates/ensembles/baselines under identical `Windows 11`, `Intel i7-1360P`, `threadpool_limits(limits=2)` conditions (`reports/efficiency.csv`). Keep `huber_log_stack_top5` (`0.431915` RMSLE, `68.19 ms` p50, `8.607 MB` dominated by `forest` `8.046 MB`) as **provisional development winner**, with forest-free `huber_log_stack_boost4` (`0.433961` RMSLE, `41.57 ms`, `0.534 MB`, `-93.8%` size) and single `gbm` (`0.435374` RMSLE, `9.34 ms`, `0.150 MB`) documented as lightweight Pareto alternatives until Phase 11 lock.
- **Sample Capacity vs. Recency & Intra-NYC Bounds**: Explicitly stamped `100,000` and `200,000` learning-curve grid points `N/A_exceeds_legal_train_50906` without fabricating counts or opening `2023`/`2024` targets (`protected_targets_opened = false`). Demonstrated that `12,726` recent (`25%`) sales outperform `50,906` stratified rows on tree families due to `2019–2021` appreciation shift, motivating temporal calibration in Phase 11, and verified `future_unseen_borough` / `leave_borough_out` failure (`0.848–1.020` RMSLE Manhattan) with explicit zero external-city transfer claims.
- **Noise/OOD Safeguarding & Three-Stage Exact SHAP Scale**: Confirmed Huber log-stacking resists `5–30%` MCAR (`+0.0067..+0.0552`) and `±5–20%` multiplicative numeric noise (`+0.0030..+0.0304`), whereas Box-Cox `ridge` explodes to `2.5681` RMSLE (`R² = -182.9`) at `±20%` noise. Adopted heuristic `ood_detector.joblib` screening (`4.84%` `2022` warned; catches `22` extreme geometry parcels and `2` range-extrapolation outliers), keeping conformal intervals deferred to Phase 11. Integer-encoded categorical inputs internally for `PermutationExplainer` (machine-precision `8.88e-15` additivity on `n = 120`) and enforced additive `log1p(USD)` + multiplicative `exp(phi)` reporting only — never fabricated additive dollars, causal renovation promises, or lending suitability claims.

## Phase 11 predictor and calibration decisions

- Use the pooled 2021 nested chronological RMSLE for the finite predictor shortlist. Within 0.001 RMSLE of the leader, prefer fewer base estimators. Use the 2022 comparison for context. Refit the fixed recipes and stack coefficients on legal development data after selection. Keep every Phase 07 candidate available for the next authorized evaluation. [Frozen predictor and rules](../reports/selection_lock.json)
- Choose interval procedures on chronological development simulations. Use independent 2023 prices for interval fitting under the lock. Report a January–September fit followed by the October–December coverage check and use the full authorized 2023 cohort for the serving parameters. Keep point estimates frozen. [Calibration evidence](../reports/calibration_report.md)
- Treat dated comparable sales, OOD diagnostics and model disagreement as distinct forms of context. Use an observed or asking amount only for the post-estimate discrepancy check. Review flags depend on the interval, practical gap and explicit input warnings. [Inference contract](INFERENCE_CONTRACT.md) · [Anomaly validation](../reports/anomaly_validation.md)
- Keep the 2024 final-test targets sealed until the project owner explicitly authorizes Phase 12.

## Phase 11 targeted verification

- Preserve the original predictor lock, model weights, preprocessing and full-year interval parameters. The disjoint Q4 replay matched the previous results. Add a property-purged sensitivity because repeated parcels appeared across the original calendar cutoff. Keep the new interval alternatives diagnostic and the 2024 targets sealed. [Calibration audit](../reports/calibration_report.md)
- Bind the deployment support disclosure separately to the locked predictor and interval parameters. Luxury, extreme low-price and weak-coverage borough warnings apply in both input modes. Flagged price disagreements require review. [Serving contract](INFERENCE_CONTRACT.md)
- Restore the selected Phase 08 forecast regression from checksum-verified model artifacts and sealed development membership when the old private cache is absent. Reconcile nested selected-candidate metrics to the historical aggregate and preserve the original cache checks wherever the files are present.

## Phase 12 final evaluation decisions

- Preserve checkpoint `29145ac` as the label-free prediction receipt and frozen protocol. All 19 comparators use the same 10,373 transaction IDs. The one-time access is recorded separately. Keep row-level predictions and the joined target snapshot in ignored local paths. [Access ledger](../reports/phase12/target_access.json)
- Preserve the Phase 11 development selection, model bytes, feature schema, intervals and warning rules. Use the 2024 outcomes only to characterize performance and its limitations. Report nominal coverage alongside empirical subgroup results and keep the serving review flags separate from unsuppressed research diagnostics. [Final evaluation](../reports/final_evaluation.md)
- Report within-2024 differences with the frozen paired calendar-week bootstrap. Describe 2022-versus-2024 changes without a cross-period significance claim. Phase 13 requires explicit authorization.

## Phase 13 interface and API

- Retain FastAPI with repository-local HTML, CSS, JavaScript and Canvas as the primary UI. Use a shared typed adapter over `src.phase11_serving` for HTTP, batch and the Streamlit analyst interface. Preserve the fitted predictor, input schema, calibration bindings and test evidence. [Web API](API_CONTRACT.md)
- Show historical 2023–2024 dates and observed coverage beside valuation results. Use past-only comparables where eligible. Present Phase 10 explanation as development evidence for the provisional predecessor and keep it out of individual valuations.
- Use five-borough development-only NYC DOF aggregates for retrospective market exploration and the dated ACRIS reference for publication-cutoff queries. Suppress price cells with fewer than 20 sales. Keep all geography and chart assets local. [UI verification](../reports/ui_test_report.md)
- Bound interactive CSV uploads to 100 rows and 256 KiB. Distinct full-input requests completed in 9.73 seconds at that limit on the verification machine. Use one local serving worker and serialize model execution for reproducible concurrent requests. [Latency samples](../reports/phase13/latency.json)

## Phase 13B reliability decisions

- Keep historical receipts unchanged. The Phase 10 startup check accepts exact bytes or LF/CRLF-equivalent text. Binary files still require an exact match.
- Reject non-finite fields before caching. Report unavailable or changed local artifacts as 503.
- Add the floor-range warning in the shared adapter, using the saved development range. Keep hash-bound Phase 11 code, estimates and intervals unchanged.
- Keep the global intervals. Existing Q4 2023 comparisons are exploratory, and any replacement needs unused evaluation data. [Reliability report](../reports/phase13b/MODEL_RELIABILITY_REPORT.md)
- Keep startup blocked when the comparable reference is missing. The offline model setup is for tests only.
- Rebuild missing test inputs in temporary locations. Install files only after checking recorded hashes or, where no file hash exists, saved aggregate tables. Use the provisional Phase 02 dataset only for its regression tests and aggregate checks.

## Final submission decisions

- Submit only the report, named `PID7_Nexus.pdf`. Remove the slides at the team's request.
- Keep app data out of the public repository. Restore it from a private package after checking every file.
- Keep one copy of the Ames models in `models/ames_legacy/`.
