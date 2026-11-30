# Phase 03 — NYC cleaning and leakage audit

**Complete.** Phase 02B's historical input Parquet matched checkpoint SHA-256 7ab42da4dfa1a823ac3de6ce8c926961bdb7e7832cf3445ffe725e3a4b3f6761. After checksum verification of the 64 restored Census inputs, the feature Parquet and six aggregate reports reproduced the published hashes. The replay returned 129,760 historical matches, 128,815 matches with the six core fields, 107,007 with the frozen freshness policy and 56 selected Phase 02B features. The 106,990 row-level coverage diagnostic does not impose a 50-populated-values requirement per property. The historical checkpoint e7eecaf remains in the current commit history.

The initial regression suite encountered a missing local pyproj installation. With pyproj 3.7.2 in the local environment, the suite exited 0 with 127 tests and 15 subtests in 14.79 seconds. The repository pins 3.8.0. Despite that local difference the baseline features reproduced byte for byte.

Phase 03 uses versioned settings and separates six feature Parquets, four development target Parquets, and audit metadata. Existing restricted targets remain in the separate protected stores. Operations against calibration and final features apply frozen rules and report aggregate counts. Substantive EDA uses development labels only. The verified runs and resource evidence are summarized below.

## Formal compliance and reconciliation

| Role | Calendar years | Persisted unique transactions |
|---|---|---:|
| Training | 2019–2021 | 54,267 |
| Validation | 2022 | 23,668 |
| Calibration | 2023 | 17,962 |
| Final test | 2024 | 10,373 |
| **Total** | **2019–2024** | **106,270** |

Both formal minimums pass. The 59 eligible inputs are 56 verified PLUTO, ACS and valuation-calendar inputs plus building area per unit, lot area per unit and building area per floor. The roster excludes property age as a near-duplicate of construction year. It still appears in audit and diagnostics. IDs and dates are outside the predictor set, and multiple encodings do not increase the count. Optional nulls are preserved. There is no per-row target-driven selection or 50-non-null-field gate. The 107,007 freshness-qualified baseline lost 737 additional rows under the Phase 03 validity rules. The sequential report records primary reasons and includes upstream eligibility and historical matching stages. [Persisted verification](../phase03/verification.json) · [Reconciliation](../phase03/sequential_waterfall.csv) · [Canonical schema](../phase03/canonical_schema.csv) · [Field-level leakage audit](../phase03/feature_leakage_audit.csv)

## Development findings

- Development retained 77,935 of 92,694 historically matched candidate sales. 2019 retained 40.47%, while 2020–2022 each retained 98.65% or more. Borough retention ranged from 81.79% to 85.28%. Freshness screening shifts the year mix, so the retained population represents eligible, sufficiently documented NYC 1–3 family sales. [Retention by year](../phase03/representativeness_sale_year.csv) · [Retention by borough](../phase03/representativeness_borough_name.csv)
- There were 86 extra exact standardized source copies in the full 2019 development inventory. The frozen primary-candidate screen excluded eight possible duplicate representations, and 37 retained candidate groups shared a parcel and sale date. Same-date rows may reflect different deeds, multiple parcels or duplicate representations. Distinct-date repeat sales are preserved. [Duplicate diagnostics](../phase03/duplicate_diagnostics.json) · [Exact copies](../phase03/exact_standardized_source_duplicates.csv)
- The retained development median was $760,000. The raw maximum of $87.4 million stayed in the development dataset. Raw, log1p and exploratory Box–Cox skewness were 21.63, −0.61 and 0.12. Box–Cox lambda was approximately 0.0805. These diagnostics do not decide the predictive target. [Target statistics](../phase03/target_transformations.csv) · [Target figures](../phase03/target_distributions.png)
- The standardized complete-case numerical development matrix used for collinearity diagnostics had 73,925 rows, 50 columns, rank 50 and condition number 25.92. The complete-case analysis is diagnostic only. [Collinearity](../phase03/collinearity.json) · [Pearson](../phase03/pearson.csv) · [Spearman](../phase03/spearman.csv) · [VIF](../phase03/vif_complete_cases.csv)
- The reports include candidate and cleaned missingness, co-occurrence, source ages, target and property-size segments, category distributions and numerical, spatial and temporal figures. Source age and property trends are uneven. The effects of missingness, regime changes and Census proxy features on predictive performance remain future experiments. [Methods and later experiments](../phase03/METHODS.md) · [Missingness](../phase03/missingness_heatmap.png) · [Spatial EDA](../phase03/spatial_price.png) · [Quarterly EDA](../phase03/quarterly_price.png)

## Reproduction and data access

Run from the repository root with the verified local Phase 02B assets. Use a new versioned output name for each complete run. A private temporary directory is promoted after a successful run, and source files remain available for retries.

```powershell
.venv/Scripts/python.exe -m src.phase03_clean --history data/processed/nyc/phase02b/historical_development.parquet --output data/processed/nyc/phase03/next_run
.venv/Scripts/python.exe -m src.phase03_verify data/processed/nyc/phase03/verified_v1 --repeat data/processed/nyc/phase03/verified_repeat
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider
```

Both final-policy runs produced identical SHA-256 hashes for all ten output Parquets and the frozen policy. The runs took 162.84 and 136.80 seconds end to end. The measured peak working set was 1,118,572,544 bytes, with approximately 1.97 GiB free before processing and no processing worker subprocess. The measured run occupied about 36.3 MB on disk. A separate first-run observation sampled approximately 30.1 MB of output staging and spill storage. [Repeat hashes](../phase03/verification.json) · [Resources](../phase03/resources.json) · [Resource sampling](../phase03/resource_observations_v1.json)

The final full suite exited 0 with 144 tests and 15 subtests in 6.80 seconds. No calibration or final targets were opened by this run. Existing private target stores remain tied to retained feature IDs and can be intersected only in their authorized phases. Published reports contain development EDA or aggregate restricted integrity counts. Application safeguards cannot prevent a person with the same OS account from directly accessing local files. Phase 04, model training and predictive holdout evaluation are awaiting authorization. [Regression output](../phase03/regression_tests.txt) · [Restricted operation log](../phase03/restricted_access.json)

The final checkpoint suite, including the updated compliance test, exited 0. 144 passed, 15 subtests passed in 7.27s. [Checkpoint test output](../phase03/final_checkpoint_tests.txt)
