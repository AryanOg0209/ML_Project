# Phase 02B historical replay

This report preserves the historical replay and feature-roster baseline at checkpoint `e7eecaf`. The subsequent audit closed the Phase 02B feature feasibility gate and measured joint coverage on the freshness-qualified records. [Current compliance matrix](COMPLIANCE_PREPARATION.md)

## Source recovery and independent execution

The nine original publisher ZIPs were restored to `data/raw/nyc/pluto/historical/`. Six came from their recorded NYC publisher URLs and three came from recorded Wayback captures. The 24v2 transfer stalled and was resumed using 68 contiguous byte ranges. The assembled ZIP matched the frozen SHA-256. Every archive matched its recorded size and SHA-256. The replay parsed the CSVs, checked the complete internal column lists and citywide BBL coverage, and matched the reviewed row counts and invalid-key exceptions. All nine bundles contain the expected edition's README. [Exact names, hashes and availability evidence](validated_local_archives.json) · [Recovery log](archive_restore_attempts.csv)

The archive dates are conservative availability bounds. README months and the dates of the underlying geometry, building and zoning inputs describe different events. All three archived publisher listings, for 22v1, 21v2 and 20v7, reproduced the exact original download links after decoding the HTTP responses. The remaining six bounds refer to dated captures of the binary URLs. Exact original publication times remain unreported by the sources. [Listing recheck](archive_listing_recheck.csv) · [Preserved capture inventory](download_page_captures.json) · [Publisher 22v1 README](https://www.nyc.gov/assets/planning/download/pdf/data-maps/open-data/pluto-readme.pdf)

The independent run re-normalized the recovered data, then joined the development candidates and the two protected feature stores. It matched **129,760 of 130,012** candidates, including **128,815** with the six baseline core attributes. There were **252 unmatched candidates**, **945 matches missing at least one core attribute**, and **zero future snapshots**. The calibration and final stores were processed through the feature-only aggregate path. Existing raw files, previous reports and Git checkpoints were preserved. [Replay totals and hashes](independent_replay_results.json) · [Borough reconciliation](replayed_historical_coverage_by_borough.csv) · [Restricted aggregate counts](replayed_restricted_historical_counts.csv)

Three independent invocations produced the same 8,111,716-byte development Parquet and the same SHA-256 as the prior audited baseline. The third run also reproduced all five aggregate CSVs byte for byte. The separately monitored cached replay completed in 14.83 seconds and peaked at 499,974,144 bytes of Windows working set in the actual replay process. The restricted aggregate stayed label-free. [Determinism and resource evidence](independent_replay_results.json)

## Freshness and size feasibility

Reference-age caps are sensitivity experiments. The all-role rows use aggregate feature and date evidence. Prices and outcome metrics played no part in policy assessment. The annual and quarterly data distinguish days since the reference date from days since the recorded availability bound. [Age by year and quarter](replayed_historical_age_by_quarter.csv) · [Full-period counts](replayed_historical_freshness_retention.csv)

| Policy | Development matched rows retained | Six-year matched rows retained | Six-year age exclusions | Six-year complete core | Pre-cleaning margin |
|---|---:|---:|---:|---:|---:|
| 180-day reference cap | 35,945 | 39,365 | 90,395 | 39,239 | −60,761 |
| 365-day reference cap | 89,476 | 101,612 | 28,148 | 100,898 | 898 |
| 730-day reference cap | 92,694 | 123,196 | 6,564 | 122,277 | 22,277 |
| No reference cap | 92,694 | 129,760 | 0 | 128,815 | 28,815 |
| Field-specific sensitivity | 92,694 | 129,760 | 0 | 107,007 after masking | 7,007 |

The field-specific experiment keeps the sale and measures usable fields independently. It retains valid land area and construction year from the demonstrated public release. It masks dynamic building characteristics and zoning if the group source date is unknown or its age is outside 0–730 days. It leaves 78,474 development rows with all six core fields. The 18v1 bundle's zoning date appears in a table with an inconsistent older header, so the experiment treats it as unknown. The restored 20v7 README supplies independently checked building, geometry and zoning dates. The all-role margin counts complete core fields under the sensitivity. Final eligibility, duplicates at deed level, source quality, and joint coverage across the eventual feature schema remain separate checks. [Development group-level age, missingness and coverage](replayed_development_freshness_policy.csv) · [Field-specific completeness](replayed_historical_field_specific_core.csv) · [Source-date ledger](documented_source_vintages.csv)

Keep verified point-in-time matches for the investigation and use field validation and age flags for potentially changed attributes. Historical comparison against the frozen 26v3 diagnostic snapshot can measure changes without using its values as model inputs. Changes can reflect methodology and corrections. The publisher documents a 19v2 unit and building-area defect for certain condominiums, code changes for extension status, and changes in building counts and construction year. The one- to three-family screen avoids relying on condo-unit data. Continue tracking the remaining applicability of those definition changes. [Replayed development comparison](replayed_historical_development_comparison.csv) · [Publisher release notes](https://data.cityofnewyork.us/api/views/64uk-42ks/files/de70955a-4677-4c7a-8e06-0f86929a5597?download=true&filename=pluto_readme.pdf)

A separate December 2018 pilot applied the frozen scope and the public 18v1 cut-off to the local DOF citywide file. It found 2,055 candidates, 2,051 matches, 2,014 complete core records and zero future snapshots. The 2018 data remain outside the frozen six-year cohort. Earlier months need a separately verified predecessor and a deed-level deduplication check before any extension. [2018 pilot](earlier_training_historical_pilot.csv)

## Feature feasibility

The audit covers all 59 roster slots and one Census reserve. Of the 59, one calendar feature is implemented and verified in the audit, 44 have observed variation and remain conditional, one lacks enough observed variation, four have an identified source with computation outstanding, and nine are proposed. The prior inventory screened out nine forbidden and nine redundant entries. No remaining candidate vectors with observed variation were exact duplicates on the audited rows. This check leaves near duplication, cross-vintage harmonization and joint completeness to verify. [Per-feature audit](replayed_feature_roster.csv) · [Prior inventory](feature_eligibility_audit.csv)

Thirty PLUTO slots had at least two observed values across 92,694 matched development sales. Landmark had only one value among 28 populated rows. Alteration age, historic district, commercial overlay and limited-height district each had fewer than 6,000 usable rows under the present null interpretation. Keep those four out of the conservative count until the historic codebooks establish whether blanks mean absence or missing information. Latitude and longitude were usable on 56,302 rows each. Their earlier release coverage needs a documented coordinate transformation or a historically dated geography source.

The 2021 Census five-year release was public on December 8, 2022. Using the next New York midnight as its availability cut-off, 1,201 historical validation matches were in scope. Thirteen selected Census features were usable on 1,200 of them. Median gross rent was usable on 1,183. The separate construction-year reserve was usable on 838. The audit used the historical 2020 tract identifier carried by the selected PLUTO release, together with the same-vintage land-area denominator for housing density. Sales before the release date require earlier ACS vintages and the matching geography. [Published ACS release](https://www.census.gov/programs-surveys/acs/news/data-releases/2021/release.html) · [Value counts and formulas](replayed_feature_roster.csv)

Even if all 44 variable conditional slots qualify, the measured roster can reach only 45 without additions. The first five additions to validate are historic LION street width, classification, intersection density and shoreline distance, plus vintage-matched NCES elementary-school distance. With the four sparse slots set aside, the gap grows to nine. The other four are historic park distance and area, subway-complex distance and acute-hospital distance. Each needs an archived payload, documented availability and a development coverage check. The four market-history features remain alternatives if dated prior-sale publication evidence and minimum per-window support can be established. Their construction must use only earlier publicly observable training references within each fold. [Exact sources and remaining methods](FEATURE_FEASIBILITY.md)

The dataset-size feasibility check passed for the audited preliminary cohort. The historically available feature set across the full period remains a Phase 02B blocker. The 2023 and early-2024 refresh gap remains a source-quality risk, with material effects represented by the field-masking and age-cap sensitivities.

## Commands and phase disposition

```powershell
.venv/Scripts/python.exe -m src.pluto_archive --manifest reports/phase02b/validated_local_archives.json --restricted-inventory --run-dir data/processed/nyc/phase02b/independent_replay
.venv/Scripts/python.exe -m src.pluto_comparison --run-dir data/processed/nyc/phase02b/independent_replay
.venv/Scripts/python.exe -m src.phase02b_freshness --history data/processed/nyc/phase02b/independent_replay/historical_development.parquet --output data/processed/nyc/phase02b/independent_replay/development_freshness_policy.csv
.venv/Scripts/python.exe -m src.phase02b_feature_roster --history data/processed/nyc/phase02b/independent_replay/historical_development.parquet --manifest reports/phase02b/validated_local_archives.json --output reports/phase02b/replayed_feature_roster.csv
.venv/Scripts/python.exe -m pytest -q --tb=short
```

The complete regression suite passed 53 tests and 15 subtests. The integration checkpoint covers the verified replay and its evidence. Feature feasibility remains a separate Phase 02B gate. Phase 03 has not begun. [Checkpoint regression log](integration_checkpoint_tests.txt)
