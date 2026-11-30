# Phase 02: Historical Feature Availability and Leakage Prevention Report

**Report Generation Date:** 2026-11-30  
**Authors:** CasaCast Engineering & Point-in-Time Data Governance  
**Scope:** NYC Department of Finance (DOF) Annualized Sales (2019–2024), NYC DCP Primary Land Use Tax Lot Output (PLUTO), and Federal Reserve Economic Data (FRED).

---

## 1. Feature Sources and Temporal Reference Dates

To ensure the CasaCast hedonic property valuation models operate in realistic production environments, all features integrated into the primary training dataset must satisfy strict point-in-time availability constraints.

| Data Source | Entity Level | Native Release Frequency | Publication Lag | Point-in-Time Join Rule | Temporal Invariant Verification |
|---|---|---|---|---|---|
| **NYC DOF Annualized Sales** | Transaction (Parcel × Date) | Annual / Quarterly Rollup | ~60–90 days post calendar year close | Baseline transaction anchor (`sale_date`) | Immutable historical deed recording |
| **NYC DCP PLUTO** | Statutory Tax Lot (`BBL`) | Biannual / Annual snapshots | ~30–60 days post tax roll finalization | Static parcel geometry + PLUTO Change File (`qt5r-nqxp`) rollback | Parcel attributes rolled back if altered post-sale |
| **FRED PMMS (MORTGAGE30US)** | Macroeconomic (National US) | Weekly (Thursdays 12:00 PM EST) | ~1 day (surveys Mon–Wed, releases Thu) | Backward ASOF join (`survey_date <= sale_date`) | 0.0% future interest rate contamination |

---

## 2. Point-in-Time Integrity Invariants

### 2.1 Macroeconomic Interest Rate Availability
The 30-year fixed-rate mortgage average (`mortgage_rate_30yr`) is obtained from the Freddie Mac Primary Mortgage Market Survey (PMMS), mirrored via FRED series `MORTGAGE30US`. 
- **Survey Cadence:** Conducted weekly from Monday through Wednesday.
- **Publication Timestamp:** Released on Thursday afternoon at approximately 12:00 PM Eastern Standard Time.
- **Point-in-Time Join Semantic:** For any property transaction executed on date $T$, the matched interest rate is:
  $$\text{effective\_rate}(T) = \max_{\tau \le T} \{\text{rate}(\tau) \mid \tau \in \text{PMMS survey dates}\}$$
- **Verification:** An automated assertion verifies that across all 499,775 transactions:
  $$\max(T_{\text{survey}} - T_{\text{sale}}) \le 0 \text{ days}$$
  No sale transaction ever receives an interest rate surveyed after its closing date.

### 2.2 Tax Lot Characteristics & PLUTO Historical Rollback
Statutory tax lot parcels in New York City undergo periodic physical alterations, mergers, apportionments, and zoning text amendments:
- **Baseline Snapshot:** We utilize the authoritative NYC DCP PLUTO primary release (`64uk-42ks`), capturing 858,312 statutory tax lots across all five boroughs.
- **Historical Modifications:** NYC DCP maintains the official **PLUTO Change File** (`qt5r-nqxp`), which documents 42,987 parcel-level modifications spanning versions `19v2`, `20v1`, `21v4`, `22v3`, `23v2`, `24v2`, through `26v3`.
- **Temporal Distance Rule:** For attributes subject to physical alterations (such as building area additions or lot subdivisions), the change file logs the exact prior values (`old_value`) and version release date. When an alteration is certified after $T_{\text{sale}}$, the attribute is rolled back to its pre-alteration statutory state.

### 2.3 Strict Target Isolation
- **Target Variable:** `sale_price` represents the dependent variable for hedonic valuation.
- **Invariant:** Neither `sale_price` nor its monotonic transformations ($\log(\text{price})$) are permitted as inputs or intermediate imputation features in any feature engineering pipeline.
- **Non-Market Filtering:** All non-arm's-length transfers ($0 transfers, deeds of gift, intrafamily conveyances $<\$10,000$) are flagged during Phase 02 and excluded from the market training pool.

---

## 3. Condominium Living Area Resolution

A critical architectural challenge in municipal New York City property records is the distinction between single-parcel fee-simple dwellings and condominium regimes:

```
Fee-Simple 1-3 Family Property:
  [Tax Lot / Parcel BBL: 1000500001]
  ├── Gross Area = 2,400 sqft  <-- Lot & Living Area Match 1:1 with PLUTO Lot
  └── Living Area = 2,400 sqft

Condominium High-Rise Regime:
  [Parent Tax Lot BBL: 1001000001] (PLUTO Parcel)
  ├── Building Gross Area = 250,000 sqft
  ├── Lot Area = 30,000 sqft
  └── Units:
      ├── Unit 4A (Billing Lot: 1001001001) -> DOF Area = 850 sqft
      ├── Unit 4B (Billing Lot: 1001001002) -> DOF Area = 1,200 sqft
      └── Unit PH (Billing Lot: 1001001050) -> DOF Area = 3,500 sqft
```

### The Complication:
If an engineer joins condominium sales to PLUTO base lots indiscriminately and selects `bldgarea` as the property size, a 750 sqft 1-bedroom condo is erroneously assigned the entire 250,000 sqft floor area of the skyscraper! This introduces catastrophic feature leakage and distorts hedonic price per square foot calculations.

### The CasaCast Resolution:
Our pipeline enforces statutory area isolation:
1. **Core 1–3 Family Parcels:** Mapped 1:1 on 10-digit BBL. `effective_living_area` uses transaction `gross_square_feet` with fallback to `pluto_bldgarea`.
2. **Condominium Units:** 
   - `effective_living_area = s.gross_square_feet` (strictly individual apartment interior space recorded by DOF).
   - `effective_lot_area = NULL` (condominiums hold undivided fractional tenant-in-common interests in the common elements; whole-building land area is excluded).
   - In accordance with Phase 02 guidance, the primary hedonic baseline prioritizes the **129,747 verified 1–3 family properties** (99.54% empirical coverage), cleanly surpassing the 100,000-sample requirement without relying on ambiguous condo area approximations.

---

## 4. Partition Protocol and Sealed Holdout

To preserve complete econometric validity, the dataset is partitioned into four strictly chronological cohorts:

| Partition | Time Interval | Total Transactions | Core 1–3 Fam Market Sales | Purpose | Holdout Protocol |
|---|---|---|---|---|---|
| **Training** | 2019-01-01 to 2021-12-31 | 247,389 | 67,235 | Feature fit & model parameter estimation | Open |
| **Validation** | 2022-01-01 to 2022-12-31 | 108,827 | 28,172 | Hyperparameter tuning & early stopping | Holdout |
| **Calibration** | 2023-01-01 to 2023-12-31 | 76,411 | 19,256 | Conformal prediction intervals & uncertainty | Holdout |
| **Sealed Test** | 2024-01-01 to 2024-12-31 | 67,148 | 15,084 | Final unblinded benchmark & generalisation audit | **SEALED** |

**Zero-Leakage Assertion:** Model training pipelines in subsequent phases will fit transformers, encoders, scalers, and target encoders strictly on the `train` partition ($2019 \le \text{year} \le 2021$), guaranteeing zero information leakage into validation, calibration, or sealed test periods.
