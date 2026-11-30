# Phase 13B data integrity

The 10 runtime files match their recorded hashes. The production app and tests read the development and comparable data they need. The audit script checks file hashes and uses saved aggregates for its totals. All 33 Phase 02 source files also match, and the rebuilt Phase 02 join matches three saved tables. Those sources and the provisional dataset include 2024 sale prices. They were used only for regression tests and aggregate checks. The Phase 12 target files were not opened, and no 2024 outcome was used for modelling or calibration. The full historical, duplicate-handling and leakage replay was **not run**.

| Year | Retained rows | Retained from the final cleaning stage |
|---|---:|---:|
| 2019 | 9,515 | 40.5% |
| 2020 | 18,492 | 98.8% |
| 2021 | 26,260 | 99.2% |
| 2022 | 23,668 | 98.7% |
| 2023 | 17,962 | 98.5% |
| 2024 | 10,373 | 55.1% |
| **Total** | **106,270** | |

Percentages use the retained and excluded totals in [cleaning reconciliation](../phase03/cleaning_reconciliation.csv). They exclude earlier eligibility filters. The saved total meets the 100,000-row requirement, and the lock-pinned schema has 59 model features. [Integrity results](integrity.json)

The smaller strict modelling population has 73,299 development rows and 17,377 calibration rows. It should not be confused with the cleaned dataset. [Final evaluation](../final_evaluation.md)

## Uneven retention

The `missing_or_stale_core` rule removed 13,478 records in 2019 and 8,156 in 2024. Earlier reports link these gaps to zoning dates and old PLUTO facts. The 2024 evaluation has 4,064, 1,294, 122 and 4,893 rows in Q1–Q4.

Selection bias cannot be ruled out. The 2024 results describe the retained population, not all eligible 2024 sales. Q3 results have little support. This does not make the reported calculations incorrect. Cleaning thresholds were not changed. [2024 rows](../final_interval_coverage.csv) · [Earlier source audit](../phase02b/COMPLIANCE_PREPARATION.md)

The target is recorded sale price. Available data does not reliably identify every unusual transfer. A price filter is not proof of an arm's-length sale.
