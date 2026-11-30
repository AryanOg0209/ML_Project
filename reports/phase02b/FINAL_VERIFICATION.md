# Phase 02B final blocker verification

The subsequent run restored all nine archives and independently verified the historical counts. This document records the earlier pass. Use the replay for current freshness, archive and feature evidence. [Current historical replay](REPLAY_VERIFICATION.md)

**Status is BLOCKED.** The frozen sales and protected stores were reproduced from official files. Completing the historical property-field audit requires the reviewed PLUTO payloads from the prior machine. No new 2023 or early-2024 release bytes were recovered. The feature path is documented and measured at the source level, with the final cohort audit still open.

## Record reconciliation

The SHA-256 of each of the 30 publisher workbooks matched the frozen manifest. Re-parsing the workbooks reproduced 499,775 raw records and the complete frozen waterfall of 130,012 preliminary candidates, including 92,796 on the development side. All 30 standardized partitions and the four restricted feature and target stores reproduced the prior hashes byte for byte. The frozen $10,000 screen remains a preliminary criterion. [Real sales run](final_sales_reproduction.json) · [Frozen source hashes](../source_manifest.csv)

| Stage | Records | Evidence |
|---|---:|---|
| Raw annualized sales | 499,775 | Reproduced from the exact publisher files |
| Preliminary candidates | 130,012 | Reproduced under frozen scope, validity, price and possible-duplicate rules |
| Exact historical parcel matches | 129,760 | Reconciled from prior development and restricted aggregate outputs, with 252 unmatched |
| Matches with all six core fields | 128,815 | Reconciled from the prior threshold and restricted tables, with 945 matched rows missing at least one core field |
| Final model-eligible transactions | Pending | Phase 03 performs eligibility, cleaning and feature compliance checks |

The six-field predicate checks positive building area, lot area, construction year and residential unit count, plus present historical building class and primary zoning. The development portion contributed 92,060 six-field records, calibration 18,075 and the final holdout 18,680. The committed outputs reconcile to zero future matches. An independent row-level replay of those three historical totals could not start without the reviewed ZIPs. [Year-by-year reconciliation](final_baseline_reconciliation.csv) · [Previous historical evidence](COVERAGE_VERIFICATION.md)

## Historical coverage and freshness

The five priority PLUTO CSV URLs and their five official unclipped MapPLUTO alternatives all returned HTTP 404. The Wayback availability endpoint returned no exact payload captures for those ten URLs. Common Crawl checks returned five 404s, four 503s and one 504, which leaves the timed-out or unavailable searches inconclusive. A dated NYC Planning presentation confirms that 23v3.1 appeared on the public download page by March 2024. That establishes a release lead, with no verified recoverable payload. The nine already reviewed releases were kept in their existing manifest. [Source probes](final_source_probes.csv) · [Manual archive manifest](MANUAL_DOWNLOAD_REQUIRED.md) · [NYC Planning presentation](https://www.nyc.gov/assets/brooklyncb1/downloads/pdf/meeting-minutes/03-12-24-Public-Hearing-Minutes.pdf)

The replayed sale dates and reviewed release timestamps determine exactly which candidate sales fall on either side of each age threshold. Without historical parcel rows, the 2023 and 2024 matched and six-field counts can be bounded by the recorded annual unmatched and missing-field totals. The published development counts are exact. Borough and quarterly files distinguish measured candidate dates and aggregate bounds on the historical matches. The age files show both the release reference proxy and the time since public availability evidence. [Borough coverage](final_match_coverage_bounds.csv) · [Annual and quarterly age bounds](final_snapshot_age_bounds.csv) · [Retention by year](final_retention_bounds.csv)

| Maximum reference age | Historical matches retained | Historical matches excluded for age | Retained with six core fields |
|---|---:|---:|---:|
| 180 days | 39,277–39,365 | 90,395–90,483 | 39,023–39,260 |
| 365 days | 101,478–101,628 | 28,132–28,282 | 100,571–101,032 |
| 730 days | 123,148–123,236 | 6,524–6,612 | 122,203–122,440 |
| No universal age cap | 129,760 | 0 | 128,815 |

The latest documented reference-age median is bounded at 406–407 days for 2023 and 673–675 for 2024. The corresponding p90 bounds are 540–545 and 818–819 days. The old development comparison counted 6,900 building-area differences among 92,094 comparable observations. A median of 215 days in 2022 reconciles with the refreshed date-based calculation. Observed changes vary by field and can include corrections and schema changes as well as physical changes. The refreshed borough, quarterly, threshold and field outputs are implemented alongside the historical join so they can be rerun from the original files. [Date-derived age bounds](final_snapshot_age_bounds.csv) · [Previous field comparison](historical_development_comparison.csv)

Retain the valid, exact point-in-time matches for the Phase 02B candidate inventory. Report age by field group, flag stale observations and keep unsupported or materially time-sensitive values unavailable. Use 180, 365 and 730 days as sensitivities. A 365-day blanket exclusion leaves just 571–1,032 six-field records above the minimum before cleaning. A 730-day cap leaves more pre-cleaning headroom but disproportionately removes early- to mid-2024 records. Compare field disagreement, missingness and cohort distortion on development data before refining the modelling policy. Later archive recovery is useful for improving specific fields without an arbitrary record-level cutoff.

The separate published citywide sales export had 25,069 preliminary 2016 candidates, 26,135 for 2017 and 25,370 for 2018 under equivalent available filters. Of those, 2,055 2018 candidates occurred after the first reviewed PLUTO availability date. Its local SHA-256 is `cbc1c2914fb114dd227b5efe283a86e6c4d03ae9f0b9a6e7bb36e85cc7980a94`. An earlier full-year extension needs an independently dated prior parcel release and an exact historical match and deduplication audit. No extra training years enter the frozen record count. [Earlier-year counts](earlier_training_feasibility.csv) · [DOF citywide export](https://data.cityofnewyork.us/d/w2pb-icbu)

## Feature and holdout controls

The independent review records 73 features, including four direct PLUTO columns previously tracked through legacy aliases. The 59-slot feasibility roster includes 14 area-level Census estimates with measured variation and usable source coverage in the 2021 data. The transaction-level audit has yet to establish 50 meaningful inputs. Keep location and time versions explicit, and resolve redundancy and missingness on development data. [Feature feasibility](FEATURE_FEASIBILITY.md) · [Feature eligibility review](feature_eligibility_verification.csv)

Mortgage rates remain excluded. A downloaded ALFRED sample for the November 23, 2022 vintage confirmed the Wednesday observation at 6.58%. Its SHA-256 is `d27dbfc465030b1b69f35a052c4b30ccc206e02004d98bc6ffebdb9b60ba8e50`. One vintage cannot establish all historical first publications or revisions. For a future approved daily vintage, use the next New York midnight when the time of publication is unknown. Apply the same distinction between observation and publication date to Census, transit and amenities. [ALFRED sample](https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=MORTGAGE30US&cosd=2022-11-10&coed=2022-11-24&vintage_date=2022-11-23) · [Source availability and access](ACCESS_AND_MACRO.md)

Actual calibration and final feature/target IDs matched 18,299 and 18,917 times respectively with no duplicate IDs. The target file checks projected only transaction IDs. Ordinary development now checks file paths and date metadata before any classification of sales labels. Adversarial cases cover both protected roles, wrong partition paths and years, restricted schema poisoning, and a feature-only historical query with no target file present. The same OS account can read the preserved raw or split files directly. [Real store verification](final_sales_reproduction.json) · [Holdout tests](../../tests/test_nyc_access.py)

## Verification checklist

| Requirement | Status | Evidence or next action |
|---|---|---|
| Exact 2019–2024 DOF inputs and frozen candidate counts | PASS | 30 matching workbook digests and identical standardized partitions and restricted aggregates |
| Previously reported matched and six-field totals reconcile | PASS | Independent aggregate reconciliation of 129,760 matches and 128,815 six-field records |
| Row-level historical replay, parcel checksums and fresh reproduction of zero future joins | BLOCKED | Restore the nine original ZIPs and match hashes in the reviewed manifest |
| New historical 2023 and early-2024 release acquisition | BLOCKED | Request a citywide publisher archive and dated proof for 23v1 or 23v2; request 23v3.1 or 24v1.1 for the start of 2024 |
| Freshness analysis and defensible interim policy | PASS | Known development results and conservative held-out bounds; retain provenance-valid matches with field-level controls |
| Exact held-out borough match counts, age quantiles and characteristic changes from a fresh replay | BLOCKED | Run the historical and development comparison commands using the reviewed original files |
| Development input profiling and a feasible path to 50 features | PASS | Source-backed shortlist, Census measurement and field profiler ready for the restored historical records |
| Evidence of 50 distinct historical inputs on the modelling cohort | BLOCKED | Restore the historical files, verify harmonized profiles and complete dated Census/geographic joins |
| Historical mortgage policy | PASS | Retain exclusion pending a complete timestamped vintage series |
| Full-period size margin and earlier-year feasibility | PASS | Frozen aggregates, retention bounds and earlier-year inventory; formal eligibility remains a Phase 03 check |
| Application-level holdout guard and actual protected stores | PASS | Adversarial tests, byte-identical stores, ID-only parity and shared-OS-account limitation |
| Deterministic local execution | PASS | Real sales partitions and restricted outputs reproduced byte for byte; the unit test also compares cached historical Parquet hashes |
| Full automated regression suite and frozen Phase 02 baseline | PASS | 51 tests and 15 subtests passed, including SHA-256 checks on all 33 source files |
| Git verification checkpoint | BLOCKED | Await all required Phase 02B checks |

The suite completed in 12.98 seconds. The focused Phase 02B suite passed 25 tests. The frozen PLUTO 26v3 and Change File matched their recorded hashes, and the provisional join reproduced 499,775 rows for the regression checks. That rebuild ran with the legacy reports disabled, so it did not recalculate holdout outcome distributions. The historical replay command separately stopped at the missing `nyc_pluto_18v1.zip`, the first of the nine reviewed archives. [Frozen source manifest](../source_manifest.csv) · [Phase 02 regression tests](../../tests/test_phase02_integration.py)

## Resume the remaining verification

Copy the original reviewed ZIPs into `data/raw/nyc/pluto/historical/` from the prior workspace or approved archive storage. Check SHA-256 against the reviewed manifest. Request the listed refreshes from NYC DCP’s Open Data team with the exact version and the file's dated availability evidence if the source owner can supply them. A citywide MapPLUTO equivalent requires a versioned schema and documented completeness before use. [Reviewed archive checksums](validated_local_archives.json) · [Manual download details](MANUAL_DOWNLOAD_REQUIRED.md)

```powershell
.venv/Scripts/python.exe -m src.pluto_archive --manifest reports/phase02b/validated_local_archives.json --restricted-inventory
.venv/Scripts/python.exe -m src.pluto_comparison --historical-only
.venv/Scripts/python.exe -m pytest tests/test_nyc_access.py tests/test_phase02b.py tests/test_pluto_archive.py -q
.venv/Scripts/python.exe -m pytest -q --tb=short
```

For the repeat historical run, confirm the Parquet SHA-256, exact aggregate counts, independently checked field provenance and absence of future publication timestamps. `--historical-only` permits this audit without the obsolete contemporary comparison input. The full comparison requires the frozen contemporary PLUTO baseline. Treat both the record and feature gates as pending Phase 03 compliance findings.
