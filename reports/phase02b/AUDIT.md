# Phase 02B historical integration audit

**Blocked.** The Phase 02 integrated Parquet and earlier join coverage, eligibility and reconciliation reports are provisional. The Parquet is unsuitable for NYC model training.

## Confirmed leakage

The acquired Socrata CSV is identified as PLUTO 26v3 in the Phase 02 manifest (858,312 source lots, 334,566,473 bytes). The manifest repeats 2026-11-23 as its publication and effective date. Those are Phase 02 assertions, and the reference date and exact publication date lack independent release evidence. The payload is contemporary relative to all 2019–2024 sales. The same snapshot supplied every year.

In src/acquire.py the two payloads are downloaded separately. In src/integrate.py lines 421 and 458–533 the Change File path is assigned but never queried by the historical join. The join uses BBL alone. DCP describes the Change File as a record of selected DCP edits, with old and new values and reasons. It does not establish complete parcel or source-agency revision history. Parcel subdivisions, mergers and conversions need independent temporal evidence. The matching policy uses exact BBL only.

The affected PLUTO projections are cd, ct2010, cb2010, schooldist, council, pluto_zipcode, firecomp, policeprct, healthcenterdistrict, healtharea, sanitboro, sanitdistrict, sanitsub, zonedist1, pluto_bldgclass, landuse, pluto_easements, ownertype, pluto_lotarea, pluto_bldgarea, numbldgs, numfloors, pluto_unitsres, pluto_unitstotal, lotfront, lotdepth, bldgfront, bldgdepth, ext, proxcode, irrlotcode, lottype, bsmtcode, assessland, assesstot, exempttot, pluto_yearbuilt, yearalter1, yearalter2, histdist, landmark, builtfar, residfar, commfar, facilfar, condono, xcoord, ycoord, latitude, longitude and pluto_version. The effective area columns inherit exposure where they fall back to PLUTO. Building and lot attributes can change through construction, corrections or parcel lineage. Administrative geography, zoning, ownership, valuation and jurisdictional assignments can change through policy or source updates.

Development-year exposure was **254,418 of 345,121 transactions (73.72%)**. The original 1–3-family flag had **158,781 of 159,610 matches (99.48%)**. Exposure means the source was unavailable at prediction time. Actual changed values and record-level historical comparisons require acquired historical snapshots.

## Archive and manual intervention

The current and legacy NYC DCP archive routes returned HTTP 403 from the execution environment. NYCPlanning/db-pluto returned ten release-note entries and no attached data assets. NYCPlanning's [20v7 release notes](https://github.com/NYCPlanning/db-pluto/releases/tag/20v7) link this exact official filename, [nyc_pluto_20v7_csv.zip](https://www1.nyc.gov/assets/planning/download/zip/data-maps/open-data/nyc_pluto_20v7_csv.zip). The link redirects and returns HTTP 403. Archive size and checksum were unavailable. Notes publication time is recorded separately from data availability.

1. Open the official 20v7 link above from a network that can reach NYC.gov.
2. Save the original ZIP to data/raw/nyc/pluto/historical/nyc_pluto_20v7_csv.zip. Keep bundled documentation and record the downloaded checksum with Get-FileHash -Algorithm SHA256.
3. Obtain documented public availability and source vintages for that exact payload. 20v7 is a candidate for late 2020 onward, subject to the availability date and superseding releases.
4. Obtain archived CSV links and dated documentation directly from [DCP](https://www.nyc.gov/content/planning/pages/resources/datasets/mappluto-pluto-change) or DCPOpendata@planning.nyc.gov for the remaining periods. Request a release demonstrably available before early January 2019 and releases through December 2024. A version label alone is insufficient evidence. If an appropriate predecessor is unavailable, early sales must remain unmatched.

Historical schema, join coverage and snapshot ages remain unmeasured. Published GitHub notes describe vintage differences, including stale sub-area measurements until 21v3 and special district code changes in 21v2.

## Eligibility and reconciliation

There are **92,796** development candidates after scope, date and BBL checks, the preliminary $10,000 screen and eight possible duplicate exclusions. This is a pre-historical count. At $1, 96,465 scoped rows remain before deduplication. The threshold table uses development data. No threshold proves deed status. ACRIS deed and transfer-tax records may corroborate transaction types, subject to validated linkage and code interpretation. Present/final-roll DOF fields and other annual-file characteristics lack verified pre-sale availability. The candidate pool has no verified path to 100,000 cleared rows yet. Investigate backward extension with matching vintages. Census, transport, amenities, CPI and housing indices remain prospective sources pending vintage and availability checks. Historical market aggregates are deferred.

## Mortgage and final evaluation

The old macro join compares observation date to sale date and assigns identical publication dates. There were **78,062** same-day development joins. The enhanced PMMS uses mortgage applications and was introduced 2022-11-17. Freddie Mac documents publication at noon Eastern on Thursdays with holiday exceptions. A date-only midnight cutoff needs the actual release timestamp and an appropriate historical vintage. Latest FRED observations are excluded pending validation. [Freddie Mac PMMS](https://www.freddiemac.com/pmms) · [FRED MORTGAGE30US](https://fred.stlouisfed.org/series/MORTGAGE30US)

Phase 02 parsed 2024 labels and used price filters and summaries across all years. Phase 01 pilot access needs separate verification. The Phase 02B cohort loader reads 20 development-only partitions. The contemporary exposure query projects counts and date metadata only. Existing 2024 labels remain in legacy paths readable by repository code. Restricted storage and complete access logs remain open. No final model or final-period evaluation was run.

## Verification and resources

Baseline regression command: .venv/Scripts/python.exe -m pytest -q. Exit 0, 26 tests and 15 subtests, 4.18 seconds. Initial free memory was approximately 2.07 GiB. The development audit used two DuckDB threads and a 256 MB configured limit. No historical payload was downloaded. Full historical peak resources, spill consumption and throughput remain unmeasured.

The post-remediation suite returned exit 0 with 31 tests and 15 subtests in 3.73 seconds. The five new cases exercise exact availability boundaries, missing prior releases, superseding releases, missing parcels and invalid inputs. Runtime and observed peak working set for the development audit are in resources.json. The verified historical manifest has zero accepted releases. No checkpoint was created because mandatory gates remain open.

## Acquisition follow-up

The archived DCP pages produced exact release-specific links, including the 18v1 pre-2019 predecessor and releases through 24v4. The archive listings and HTTP results are in historical_archive_inventory.csv and download_page_inventory.csv. The 2018-11-30 binary capture index is evidence of public 18v1 availability at that date, subject to payload verification and reference-date documentation. DCP live download URLs returned 403 or 404. The dated listings give conservative evidence that a product was listed by the capture date. They do not establish exact publication or agency vintage dates.

The complete pre-historical candidate count is 130,012 under the frozen scope and price screens, including 18,299 calibration and 18,917 final evaluation candidates. The restricted count exported only annual totals. Continued use of the separate 2019–2022 development loader prevents the new matching command from reading calibration or evaluation labels. Legacy copies remain accessible on disk, so stronger access control is still open. Reported candidate counts do not establish that the historical, feature or cleaned-size gates pass.

The local resume command checks hashes, citywide parcel CSV contents, schema and duplicate BBLs, and uses the historical matcher. It has been tested with synthetic fixtures for intake and join boundaries. Official download outcomes and manual actions are tracked separately from the empty verified release manifest. Full regression exit 0, 36 tests plus 15 subtests in 5.47 seconds.

An ALFRED probe returned HTTP 200 for 2022-11-16, 2022-11-17 and 2022-11-23 vintages. The November 17 observation first appears in the November 17 extract and the holiday-week observation appears on Wednesday November 23. Daily vintages do not identify an intraday timestamp. Dates with verified daily vintages but no time-of-day evidence can begin at midnight New York time the following day, subject to coverage and revision validation. No mortgage feature was added to the pilot.

The earlier empty-manifest and uniform archive failure statements describe the first audit pass. The follow-up recovered historic ZIPs. For measured pilot coverage, acquisition status and remaining freshness gaps, see MILESTONE.md and verified_historical_manifest.csv.
