# Phase 02B historical coverage verification

The subsequent verification reproduced the frozen sales input and narrowed full-period age and retention bounds. The updated checklist documents the distinction between reproduced sales, reconciled historical aggregates and the still-blocked independent parcel replay. [Latest verification](FINAL_VERIFICATION.md)

**Blocked on late-period freshness and feature eligibility.** The archived payloads and published pilot were independently checked. The original Parquet reproduced 92,796 development candidates, 92,380 matched, zero future-snapshot joins, 7,704 building-area differences among 91,766 comparable records and a 1,032-day 2022 median reference age. The restricted operational recount reproduced 130,012 preliminary records. This covers four logical roles over six calendar years.

The refreshed run used nine reviewed releases. It matched 92,694 of 92,796 development records and reduced the 2022 median reference age to 215 days. Restricted 2023 and 2024 matching read the separate feature stores and emitted counts only. Across all years, 129,760 of 130,012 candidates matched, with zero future-snapshot joins. Of these, 128,815 have six measured core fields. This is an operational core-field count before a freshness policy and Phase 03 feature/cleaning gates. At least 76.92% of preliminary candidates must survive all gates to reach 100,000.

| Maximum proxy age | Development retained | Six core fields present |
|---|---:|---:|
| 90 days | 14,281 | 14,253 |
| 180 days | 35,945 | 35,840 |
| 365 days | 89,476 | 88,880 |
| 730 days | 92,694 | 92,060 |
| No maximum | 92,694 | 92,060 |

Treat 365 days as the development investigation target. Keep snapshot age and source-group ages in audit metadata, and preserve stale matches separately. Do not freeze a cutoff from the late-period cohort. The current 22v1 carry-forward into 2023 and early 2024 is adequate for chronological matching but fails to demonstrate freshness.

The refreshed comparison found 6,900 building-area differences among 92,094 comparable development records. The average absolute building-area difference across all comparable records was 325.49 square feet. The comparison includes land area, year built and listed alterations, zoning, building class, land use, units, floors and FAR. Differences may reflect code revisions, measurement changes, administrative corrections or physical changes. Source data alone cannot attribute individual differences. Land-use codes are categorical. Percentage differences exclude zero historical denominators.

The NYC feature audit classified 35 conditionally eligible, 16 pending further evidence, 9 forbidden and 9 redundant among 69 candidates. No feature is counted as production-verified. Case normalization and nullable projections support the audited subset. Broader version-specific categorical harmonization, field evidence and full missingness audits remain open. ACS, dated DOF rolls and DOB permit histories are feasible supplements. Learned comparable-sale features remain deferred.

Direct 2023 archive URLs and exact Wayback index probes did not produce usable publisher binaries. A candidate ArcGIS 23v2 copy was rejected because it is a third-party 12,455-record subset. Release 20v5 is retained as a rejected-for-intake copy because its nominal CSV member is itself a ZIP and needs separately verified nested extraction. The remaining acquisition priority is 22v3 and a 2023 refresh, followed by 23v3.1 or 24v1.1 for early 2024. The official DOF inventory lists annualized sales for 2014, 2016 and 2018. Prior PLUTO releases are documented but a matching, permissioned and publication-verified extension has not been assembled. No training years were extended. [DOF annualized sales](https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page) · [Rejected 23v2 subset](https://services.arcgis.com/5e8P2PHwGNSRUvq3/arcgis/rest/services/MapPLUTO_23v2__Subset/FeatureServer/0)

The eight-release cold validation and integration run took 469.74 seconds. Its cached rerun took 13.01 seconds and produced an identical Parquet hash. The final nine-release Parquet also reproduced byte for byte in an 11.38-second cached run. Observed Windows peak working set for the eight-release run was 629,243,904 bytes. Free RAM measured before processing was about 2.1 GiB. Sampled temporary storage reached 121,176,064 bytes, which is a lower bound on peak. No Python worker processes were launched. See the resource JSON files for sizes, hashes and throughput.

Mortgage rates remain excluded. The publication and revision selector has explicit boundary tests. Restricted final features and targets are stored separately, and ordinary loaders reject both held-out roles. The same filesystem account can access legacy originals, as documented in ACCESS_AND_MACRO.md. No predictive holdout evaluation, final training, Phase 03 work or verification checkpoint was performed.

Latest full regression: .venv/Scripts/python.exe -m pytest -q, exit 0, 46 tests and 15 subtests in 8.55 seconds. Git diff whitespace checks passed and checkpoints e917fc0 and 2e35fa0 remain intact.
