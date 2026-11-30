# Phase 02B compliance preparation

The local historical integration checkpoint is `e7eecaf`. It contains code, tests, source manifests and aggregate evidence. The nine original ZIPs, processed Parquets and restricted labels stay in ignored data directories. The nine archive hashes and the development artifact hash were rechecked before the checkpoint. [Replay commands and hashes](REPLAY_VERIFICATION.md) · [Checkpoint tests](integration_checkpoint_tests.txt)

## Record reconciliation

| Outcome | Year and source | Transactions |
|---|---|---:|
| No exact historical BBL match | All years | 252 |
| Historical match missing at least one of the original six core fields | All years | 945 |
| Six core fields present, zoning source date unverified | 2019, PLUTO 18v1 | 13,586 |
| Six core fields present, building and zoning both older than 730 days | 2024, PLUTO 22v1 | 8,154 |
| Six core fields present, building alone older than 730 days | 2024, PLUTO 22v1 | 68 |
| All six core fields pass the 730-day field-specific check | All years | 107,007 |
| Frozen-screen candidates | 2019–2024 | 130,012 |

The 252 unmatched candidates leave 129,760 matches. The 945 original incompletes leave 128,815 with all six core fields. Of those, 21,808 fail the field-specific check, leaving 107,007. No record had a negative building or zoning age. No original complete-core match had an unverified building date, two unverified dates, or stale zoning alone. [Exclusive outcomes by year, borough, property type and release](historical_core_exclusions.csv)

| Borough | 2019 unverified zoning date | 2024 both groups old | 2024 building alone old |
|---|---:|---:|---:|
| Bronx | 1,733 | 868 | 7 |
| Brooklyn | 3,680 | 2,336 | 15 |
| Manhattan | 151 | 97 | 0 |
| Queens | 5,592 | 3,226 | 32 |
| Staten Island | 2,430 | 1,627 | 14 |
| Total | 13,586 | 8,154 | 68 |

The 18v1 zoning date appears in a table with an inconsistent older release header. The 22v1 building and zoning sources are dated April 28 and April 30, 2022, respectively. The two-day difference accounts for the building-only cases. The six core attributes are lot and building area, year built, residential unit count, building class and primary zoning. [Source-group dates](documented_source_vintages.csv)

Unmatched candidates need verified parcel recovery before inclusion in the matched cohort. The 945 incomplete matches require field validation or a documented missing-value policy before counting toward a complete-core gate. The 21,808 age and date exclusions identify unavailable dynamic fields. Preserve their transactions and provenance for later review. A future pipeline can mask unsupported fields, fit imputation from training data, and test explicit age or missingness indicators there. The count of 107,007 gives a **7,007-row pre-cleaning margin**, equivalent to 6.55% of this cohort. Actual deed-level exclusions, deduplication and cleaning losses remain pending.

| Policy sensitivity | Development complete core | All four roles complete core |
|---|---:|---:|
| Snapshot reference age ≤365 days | 88,880 | 100,898 |
| Field-specific date age ≤540 days | 78,474 | 98,123 |
| Field-specific date age ≤730 days | 78,474 | 107,007 |
| Field-specific date age ≤1,095 days | 78,474 | 115,229 |

The 540-day field check tests a shorter refresh interval. The 1,095-day check bounds the impact of allowing a third year of aging, which would require evidence of stability. The development result is identical across these three cutoffs and does not justify relaxing the 730-day check. The all-role counts are frozen operational diagnostics. The separately measured December 2018 pilot yielded 2,014 complete-core matches before cleaning. Extending earlier would require an evidenced predecessor release and cross-year deed deduplication. The pilot sits outside the frozen 2019–2024 roles. [Age by development stratum](historical_core_age_sensitivities.csv) · [2018 pilot](earlier_training_historical_pilot.csv)

## Feature audit

The previous 59-slot roster and Census reserve were reconciled with the generated schema. The audit adds four PLUTO candidates and 15 distinct ACS candidates, including housing stock, utility and tenure, transport behavior, monthly owner costs, and tract population per land area. It tests coverage and variation on all matched development records and on the same development subset that meets the 730-day core check. A feature must have at least 80% development coverage, at least 65% in each development year, two distinct observations and a modal share below 99.5%. Exact duplicates and numerical pairs with absolute Pearson and rank correlations of at least 0.995 are excluded. The numerical check requires at least 1,000 shared observations and 80% of the less-populated pair member. Source fields, formulas, units, variation, dispositions and missing-value rules are recorded per candidate. [Earlier roster](replayed_feature_roster.csv) · [Feature availability contract](feature_availability_contract.csv) · [Feature summary](feature_matrix_summary.json)

Sales use midnight New York time as the cutoff. Census releases with date-only publication evidence enter at the next New York midnight. The pinned 2017–2021 ACS five-year editions use native 2010 tracts through the 2019 edition and 2020 tracts for the 2020 and 2021 editions. GEOIDs preserve borough and county context. A parcel with an unavailable newer native tract can use an older published vintage on its valid older tract. Density uses land area from the same-vintage Gazetteer. The pinned set uses the 2021 release for both 2023 and 2024. Dated joins for transit infrastructure, amenities and street distances, and fold-aware market history remain proposed. [Edition and year coverage](acs_vintage_coverage.csv) · [Source checksums](census_historical_sources.csv)

Parcel geometry uses archived State Plane coordinates converted to WGS84, with a valid native WGS84 fallback. Older historic district, overlay and building alteration fields require better coverage or stronger blank semantics. A documented blank primary special-purpose zoning code can represent no special district where the parcel has a primary zoning code. Blank FEMA flags remain missing. Assessment values, owner identifiers, sales-derived targets and one-hot expansions are outside the count. [NYC PLUTO data dictionary](https://www.nyc.gov/assets/planning/download/pdf/data-maps/open-data/pluto_datadictionary.pdf)

The CSVs give observed coverage and per-property missingness without exposing restricted rows. Coverage of a published historical value and its freshness qualification are separate. The core-cohort distribution applies the same eligible feature list to the freshness-qualified rows. [Feature coverage by year, borough and type](feature_coverage_by_group.csv) · [All matched rows](usable_features_per_property.csv) · [Freshness-qualified rows](core_cohort_feature_coverage.csv)

Of 66 generated candidates, **56 qualify**. PLUTO contributes 26, ACS contributes 29 and the valuation calendar contributes one. Five candidates lack sufficient coverage and four are constant or nearly constant in development. One Census reserve remains conditional and 13 options remain proposed. Two apparent numeric duplicates, number of buildings versus building area and residential units versus lot area, failed the rank-correlation check and describe distinct quantities. No generated columns met the final duplicate rule. There are six verified features of margin against the 50-feature requirement.

| Year and role | Matched | Freshness-qualified core | Core rows with ≥50 values | Core rows with all 56 |
|---|---:|---:|---:|---:|
| 2019 training | 23,510 | 9,579 | 9,578 | 9,071 |
| 2020 training | 18,720 | 18,625 | 18,621 | 17,598 |
| 2021 training | 26,477 | 26,421 | 26,420 | 25,309 |
| 2022 validation | 23,987 | 23,849 | 23,846 | 22,362 |
| 2023 calibration | 18,237 | 18,075 | 18,069 | 16,360 |
| 2024 final test | 18,829 | 10,458 | 10,456 | 9,392 |
| Total | 129,760 | 107,007 | 106,990 | 100,092 |

Among the selected fields, the clearest later coverage reductions were tract median owner costs and gross rent. On all matches, owner-cost coverage was 97.26–98.24% by development year and 95.99–96.32% in 2023–2024. Gross rent was 98.30–99.54% by development year and 97.46–97.60% in the later years. The 2024 dynamic PLUTO source-age gap is larger than these availability changes and is accounted for in the separate core column.

## Future inference contract

- Accept an address or BBL and a New York valuation date. Confirm the resolved parcel and property scope. The API calculates calendar month from the date. User-entered facts and any later override scheme need independent reconciliation with the archived training definitions.
- Retrieve the most recent evidenced PLUTO archive public by the cutoff from a versioned catalog. Compute the documented property ratios and coordinates from that record. Keep release IDs, publication dates and source ages for audit. Return null with an explicit reason for absent, invalid or stale dynamic inputs. Keep archived observations and their ages available for preprocessing review.
- Look up the parcel's native tract in eligible Census editions. Pin the source catalog to a reviewed version with matching estimates and geography. Return null if no compatible vintage or valid estimate exists. Serving a newer valuation period requires separately reviewed source refreshes.
- Record unavailable fields explicitly. Fit any imputation on development training folds and reuse the frozen transformation at serving. Defer market aggregates until recorded publication dates and fold-local, strictly earlier reference sets can be enforced. Historic amenities require dated operational locations before inclusion. Each feature's acquisition method and scope are in the contract. [Per-feature contract](feature_availability_contract.csv)

## Evaluation access and reproduction

Training covers 2019–2021, validation 2022, calibration 2023 and final test 2024. Selection uses features from training and validation only. Restricted routines allow the exact feature schema and verify each held-out year's metadata. They publish counts and integrity evidence. This run did not open calibration or final targets, train a model, or run a model evaluation. The boundary is enforced by application paths and schema checks. A person sharing the OS account can access local files directly. [Access audit](ACCESS_AND_MACRO.md)

Run from the repository root with the pinned environment and verified local source files. Preserve the baseline Parquet and put the repeated feature run in a separate output directory.

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m src.phase02b_feature_matrix --history data/processed/nyc/phase02b/independent_replay/historical_development.parquet --output data/processed/nyc/phase02b/feature_feasibility/development_features.parquet
.venv/Scripts/python.exe -m src.phase02b_feature_matrix --history data/processed/nyc/phase02b/independent_replay/historical_development.parquet --output data/processed/nyc/phase02b/feature_feasibility/development_features_repeat.parquet --reports data/processed/nyc/phase02b/feature_feasibility/repeat_reports
```

Compare SHA-256 for the two development Parquets and their aggregate reports using `Get-FileHash -Algorithm SHA256`. [Full test output](feature_feasibility_tests.txt) · [Feature repeat evidence](feature_feasibility_replay.json)

## Compliance matrix

| Check | Result | Evidence |
|---|---|---|
| Historical integration | PASS | Nine verified archives, 129,760 exact matches and the local checkpoint. |
| Reproducibility | PASS | Independent historical and feature runs reproduced their development Parquet and aggregate report hashes. |
| Temporal leakage prevention | PASS | Zero future PLUTO snapshots. Dated ACS release boundaries and native tract checks passed. |
| Dataset-size feasibility | PASS | 107,007 freshness-qualified records, of which 106,990 have at least 50 usable candidate values. |
| Feature-count feasibility | PASS | 56 implemented, tested and sufficiently represented features across both development cohorts. |
| Inference-time feature availability | PASS | Every qualifying feature has a versioned parcel lookup, dated Census lookup or calendar calculation. |
| Holdout protection | PASS | Application guards enforce role, feature-only schema and aggregate output. Calibration and final targets stayed closed. |
| Remaining manual requirements | PENDING | Obtain explicit Phase 03 authorization. The formal gates require cleaned-record confirmation and final leakage-safe feature selection. Fresher historical PLUTO and separate OS-level access can improve the documented source and account limitations. |

**Phase 02B is complete.** Phase 03 awaits authorization. The cleaned dataset and final model input counts remain pending.
