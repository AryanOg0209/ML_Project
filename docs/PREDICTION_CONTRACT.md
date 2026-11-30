# CasaCast — Formal Prediction Contract & Modeling Specification

**Version:** 1.0  
**Phase:** Phase 01 (Dataset Selection and Prediction Contract)  
**Status:** Scope and eligibility amended in Phase 02B. Historical verification pending.
**Authoritative Standards:** `Topic7_Real_Estate_Prices.pdf` and `CasaCast_Implementation_Masterplan.md`

---

## Phase 02B amendment

The primary cohort consists of NYC one-, two- and three-family dwellings (DOF categories 01, 02 and 03), excluding condo and cooperative records. Commercial, industrial and vacant parcels are outside scope. DOF classifications are cohort evidence pending historical corroboration. Gross building area is a building-level measure and is excluded as a condominium unit-area proxy.

Use midnight in America/New_York on the recorded sale date as the prediction cutoff. Only use property snapshots with documented public availability at or before that instant. An unmatched BBL remains unmatched. Calendar partitions retain their original years.

The $10,000 threshold is a preliminary candidate screen. Arm's length status requires independent evidence. Transaction status remains uncertain for nominal and zero-price records. Distress, luxury, market status and non-market transfers require separate evidence. Genuine repeat sales remain eligible. Same-BBL, same-date, same-price repeats are possible duplicates pending deed-level evidence.

## 1. Problem Formulation & Prediction Objective

### 1.1 Objective
The primary objective of CasaCast is **point-in-time hedonic valuation** of residential real estate: estimating the fair market transaction price of a residential property at a specified valuation date $t$, using physical, zoning, geospatial, and macroeconomic information available to the market prior to or at date $t$.

### 1.2 Mathematical Formulation
The problem is framed as a supervised regression task:
$$\hat{y} = f(\mathbf{x}_t)$$
where $\mathbf{x}_t \in \mathbb{R}^d$ represents the feature vector strictly observable at or before transaction date $t$, and $y = \text{SalePrice} \in \mathbb{R}^+$ is the recorded transaction amount in nominal US Dollars ($ USD).

Because residential real estate prices follow a right-skewed, approximately log-normal distribution, the optimization is performed in natural log space:
$$z = \ln(1 + \text{SalePrice}) = \text{log1p}(\text{SalePrice})$$
Models predict $\hat{z}$, and predictions are converted back into currency for human evaluation and reporting via the inverse transformation:
$$\hat{y} = \exp(\hat{z}) - 1 = \text{expm1}(\hat{z})$$

---

## 2. Scope & Target Population

### 2.1 Geographical Scope
- **Jurisdiction:** City of New York, United States.
- **Sub-regions:** All five boroughs / counties:
  1. Manhattan (New York County, Borough Code 1)
  2. Bronx (Bronx County, Borough Code 2)
  3. Brooklyn (Kings County, Borough Code 3)
  4. Queens (Queens County, Borough Code 4)
  5. Staten Island (Richmond County, Borough Code 5)

### 2.2 Property Classes
Eligible property types are restricted to genuine residential housing:
- **01 ONE FAMILY DWELLINGS:** Detached and semi-detached single-family homes.
- **02 TWO FAMILY DWELLINGS:** Duplexes and two-family converted structures.
- **03 THREE FAMILY DWELLINGS:** Triplexes and three-family residential structures.
- **Statutory Parcel Identifier:** Borough-Block-Lot (BBL), the official 10-digit tax lot key linking transaction records to cadastral physical attributes.

*Excluded Classes:* Non-residential properties (commercial offices, retail, factories, warehouses, public utilities, vacant commercial parcels, and institutional properties) are excluded from the primary valuation model to avoid domain distortion.

### 2.3 Time Window & Volume Gate
- **Observation Window:** Multi-year observation period spanning **2019 to 2024** (6 calendar years of complete NYC Department of Finance annualized sales).
- **Volume evidence:** The frozen source files contain 499,775 transactions. Replaying the preliminary screen yields 130,012 candidates. Independent historical integration reproduced 129,760 exact matches and 128,815 with six measured core fields before final eligibility and cleaning. The $\ge 100,000$ record check is a Phase 03 gate. [Verification](../reports/phase02b/REPLAY_VERIFICATION.md)

### 2.4 Market Eligibility Criteria
- Apply the preliminary price screen described in the Phase 02B amendment.
- **Extreme Luxury Outliers:** Valid luxury market sales are preserved in the training distribution to avoid artificial truncation, but evaluated separately under the tail percentile rubric.

---

## 3. Four-Way Chronological Data Partitioning Architecture

To completely eliminate lookahead leakage, selection bias, and holdout contamination, the dataset is divided into **four logically and temporally disjoint partitions**:

```
Time Horizon: 2019 ──> 2020 ──> 2021 ──> 2022 ──> 2023 ──> 2024
┌─────────────────────────────────┬──────────┬──────────┬──────────────┐
│  Partition 1: Base Dev Train    │ Part. 2: │ Part. 3: │ Partition 4: │
│     (2019-01 to 2021-12)        │ Valid.   │ Calibr.  │ Sealed Test  │
│          ~60% of data           │  (2022)  │  (2023)  │    (2024)    │
│  - 5-Fold Expanding CV          │  ~10%    │  ~10%    │    ~20%      │
│  - Imputers / Scalers fit here  │  - Tuning│  - Conf. │ - STRICTLY   │
│  - Pipeline transformations     │  - Select│  - Anom. │   SEALED     │
└─────────────────────────────────┴──────────┴──────────┴──────────────┘
```

1. **Partition 1: Base Development Training (~60% of timeline, ~90,000–120,000 records):**
   - Spans 2019-01-01 to 2021-12-31.
   - Used for expanding-window chronological cross-validation.
   - All learned transformations (imputers, scalers, target encoders, PCA) are fit **strictly inside each cross-validation fold**.
2. **Partition 2: Model Selection & Hyperparameter Validation (~10% of timeline, ~20,000–25,000 records):**
   - Spans 2022-01-01 to 2022-12-31.
   - Used to compare out-of-fold candidate model architectures, evaluate feature ablation (Analysis A), select top-$k$ mutual information features, and evaluate cross-model ensembles.
3. **Partition 3: Independent Uncertainty Calibration (~10% of timeline, ~20,000–25,000 records):**
   - Spans 2023-01-01 to 2023-12-31.
   - Models are frozen before this partition.
   - Used exclusively for conformal prediction interval calibration and establishing practical anomaly thresholds ($\Delta_{over}$, $\Delta_{under}$).
   - **Never used for model training, tuning, or feature selection.**
4. **Partition 4: Sealed Final Evaluation (~20% of timeline, ~30,000–40,000 records):**
   - Spans 2024-01-01 to 2024-12-31.
   - **STRICTLY SEALED** until Phase 12.
   - Reserve 2024 for final evaluation. Phase 02 accessed these prices operationally during ingestion and eligibility reporting. Phase 02B development audits use 2019–2022 only.

---

## 4. Feature Space Governance & Leakage Audit

### 4.1 Permissible Feature Groups (Safe at Prediction Time $t$)
1. **Physical Parcel Dimensions (from NYC DCP PLUTO):** Lot area, gross building area, residential area, building frontage, building depth, lot frontage, lot depth, number of stories, number of residential units, total units.
2. **Age & Structural Timeline:** Effective age ($\max(0, \text{YrSold} - \text{YearBuilt})$), renovation indicator ($\mathbb{I}(\text{YearAlter1} > 0)$), years since alteration ($\max(0, \text{YrSold} - \text{YearAlter1})$).
3. **Zoning & Land Use:** Primary zoning district, commercial overlay, special district, built FAR (Floor Area Ratio), maximum permitted residential FAR, landmark flag, historic district flag.
4. **Geographic & Spatial Coordinates:** Borough, neighborhood code, community district, census tract 2020, council district, postal code, spatial coordinates ($X, Y$ State Plane New York Long Island CRS / EPSG:2263 or WGS84 latitude/longitude).
5. **Macroeconomic Market Context:** Candidate indicators include mortgage rates, inflation and regional house price indices. Require independently verified publication times or conservative availability bounds, and handle revisions before inclusion. The mortgage rate remains excluded.
6. **Fold-Safe Historical Market Context:** Trailing neighborhood median sale price computed **strictly from sales occurring prior to date $t$ within the training partition**.

### 4.2 Forbidden & Leaking Attributes (Strictly Excluded)
- `SALE PRICE`: The dependent variable. Never passed to feature transformations.
- `PRICE PER SQ FT`: Derived directly from the target sale price.
- `POST-SALE ASSESSED VALUES`: Tax assessments published after the sale date reflecting the transaction price.
- `FUTURE COMPARABLE SALES`: Any transaction occurring on or after date $t$.
- `UNAUDITED LISTING / REDUCTION DATA`: Asking prices and days on market unless proven to be unrevised pre-sale public listing records.

---

## 5. Anomaly Detection & Value Divergence Contract

### 5.1 Formulation
A core deliverable under `Topic7_Real_Estate_Prices.pdf` (p. 1) is identifying properties whose predicted fair-market value diverges sharply from observed transaction prices (potentially overvalued or undervalued properties).

### 5.2 Operating Protocol
- During standard inference, the user supplies property characteristics and valuation date $t$. The model produces:
  - Point valuation estimate: $\hat{y} = \text{expm1}(\hat{z})$
  - 80% Conformal prediction interval: $[L, U]$ derived from Partition 3 calibration scores.
- The user may optionally provide an observed sale or listing price $p$ **after** prediction.
- The inference engine computes the percentage divergence gap:
  $$\text{Gap}_{\%} = \frac{p - \hat{y}}{\hat{y}} \times 100\%$$
- Status classification:
  - **Potentially Overvalued (Above Model Estimate):** $p > U$ and $\text{Gap}_{\%} \ge +10\%$.
  - **Potentially Undervalued (Below Model Estimate):** $p < L$ and $\text{Gap}_{\%} \le -10\%$.
  - **Within Fair Market Range:** $L \le p \le U$ or $|\text{Gap}_{\%}| < 10\%$.
- Discrepancy flags are accompanied by an economic disclaimer: market divergence indicates statistical discrepancy relative to physical and geographic comparables, not a guarantee of speculative arbitrage or professional appraisal certification.

---

## 6. Intended Audience & Operational Limitations

### 6.1 Intended Users
The system is engineered for property valuation teams, residential real estate analysts, mortgage risk researchers, and urban policy planners seeking defensible, explainable valuation models.

### 6.2 Key Operational Limitations
1. **Geographical Domain:** Valid only within the five boroughs of New York City. Cannot be extrapolated to other municipalities without retraining.
2. **Temporal Support:** Valid for historical valuations within the observed economic cycle (2019–2024). Future market regimes require model recalibration.
3. **Interior Cosmetic Details:** Public tax-lot records (PLUTO) capture exterior physical dimensions, zoning, and structural age, but omit unrecorded luxury interior renovations (e.g. Italian marble countertops, custom smart-home automation).
4. **Piecewise Constant Extrapolation:** Tree-based ensemble estimators (Random Forest, CatBoost, XGBoost) cannot extrapolate linear trends beyond the maximum square footage or age observed in training data.

The Phase 03 cleaned input roster uses 59 eligible predictors under configs/phase03_cleaning.json and the published frozen policy hash. The 2019–2021, 2022, 2023 and 2024 roles remain fixed. The Phase 03 report documents modelling eligibility, valid extremes, separate target stores and the restricted use of calibration and final feature data.

## Phase 04 split freeze

The four calendar roles are unchanged. The active strict cohort has 50,906 training, 22,393 validation, 17,377 calibration and 10,373 final records after earlier parcel purges. Use the audited, checksum-verified chronological folds for development tuning. [Split diagnostics](../reports/split_diagnostics.md)
