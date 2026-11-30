# Historical alternatives feasibility

| Route | Availability and licensing | Features and usable volume | Leakage, integration and hardware |
|---|---|---|---|
| NYC historical PLUTO | Official open-data listings and some binary captures found. Direct archives returned 403 or 404. | 130,012 six-year sales candidates before point-in-time join. Verified modelling feature and post-join row counts pending. | Exact BBL joins once release metadata is documented. Process ZIPs separately and spill joins to disk. |
| NYC without PLUTO | Annual DOF files go back to 2003. ACS and official agency layers are feasible leads. Review each source's reuse terms. | Same provisional sale inventory. No measured 100,000-row, 50-feature dataset. | Higher source and parcel-linkage complexity. Date assessment rolls by publication and exclude assessed values. A later annual sale file does not prove that its physical attributes were available at sale. |
| England and Wales Price Paid plus domestic EPC | Annual Price Paid files are public under OGL v3 with address terms. Bulk EPC requires GOV.UK One Login and has licensing restrictions. | Likely adequate raw transaction volume. Count distinct joins and meaningful features only after authorized EPC access. | Address normalization and certificate version selection, with certificates available before sale. National data requires partitioned processing and disk-backed joins. |
| Ames official course dataset | Already available and reproducible in the repository. | 2,930 raw sales. Below the size requirement. | Low resource cost. Retain as legacy. |

For ACS, choose the latest ACS five-year release available at valuation and join using geography of the same vintage. Census documented that the 2020 five-year series was released March 17, 2022. Candidate fields are housing density, tenure and housing stock. Validate coverage and redundancy before including them. Assessment rolls can contribute dated building characteristics if their field-level provenance is established. DOB permits can establish permit status as of issuance or document publication. Permit issuance alone cannot establish completed renovation. Historical boundaries, amenity layers and building footprints require dated snapshots. Market statistics need fold-specific computation with lagged recorded sales and are deferred. Mortgage vintages may be retrieved from ALFRED, with noon Eastern and holiday publication effects checked separately. Current FRED history remains excluded.

- [DOF sales archive](https://www.nyc.gov/site/finance/property/property-rolling-sales-data.page)
- [Census ACS 2020 release](https://www.census.gov/programs-surveys/acs/news/data-releases/2020/release.html)
- [ALFRED mortgage vintages](https://alfred.stlouisfed.org/series/downloaddata?seid=MORTGAGE30US)
- [HM Land Registry Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-yearly-file)
- [Domestic EPC bulk data](https://get-energy-performance-data.communities.gov.uk/)

Additional official leads include the [DOF final assessment roll archive](https://www.nyc.gov/site/finance/property/property-assessment-roll-archives.page), which lists rolls back to 2009, and [historical DOB permit issuance](https://data.cityofnewyork.us/Housing-Development/Historical-DOB-Permit-Issuance/ndc8-xwx5). The Socrata view hdtm-jjv9 still serves rows marked 26v3 despite 20v6 PDF attachments. An attachment version is insufficient to identify the live data vintage.
