# CasaCast — Data Sources & Provenance Registry

This registry records every external data source evaluated, piloted, or integrated into the CasaCast valuation project, including licensing terms, collection methods, and point-in-time join keys.

---

## 1. Active Datasets

### 1.1 Primary Ingested Dataset: NYC Department of Finance Annualized Sales (2019–2024)
- **Provider:** New York City Department of Finance (DOF)
- **Local Location:** `data/raw/nyc/sales/<year>/<year>_<borough>.xlsx` (30 files)
- **Processed Parquet:** `data/processed/nyc/sales/year=<year>/borough=<borough>/data.parquet`
- **Total Ingested Transactions:** 499,775 raw transactions across all 5 boroughs (2019–2024)
- **Total File Size:** 53.62 MB raw, 14.67 MB compressed Parquet
- **Checksums:** All 30 SHA-256 hashes recorded and verified in `reports/source_manifest.csv`
- **Coverage:** Manhattan (88,487), Bronx (34,339), Brooklyn (135,625), Queens (150,037), Staten Island (41,287)
- **Statutory Attributes:** Borough, Neighborhood, Building Class Category, Tax Class at Present, Block, Lot, Easement, Building Class at Present, Address, Apartment Number, Zip Code, Residential Units, Commercial Units, Total Units, Land Square Feet, Gross Square Feet, Year Built, Tax Class at Time of Sale, Building Class at Time of Sale, Sale Price, Sale Date.
- **License:** NYC Open Data Terms of Use (Public Domain equivalent for NYC municipal data)
- **Status:** ACQUIRED, STANDARDIZED, AND INTEGRATED (Phase 02)

### 1.2 Primary Parcel Characteristics: NYC DCP PLUTO (`64uk-42ks`)
- **Provider:** NYC Department of City Planning (DCP)
- **Local Location:** `data/raw/nyc/pluto/pluto_latest.csv` (334.5 MB)
- **Processed Parquet:** `data/processed/nyc/pluto/pluto_lots.parquet` (64.75 MB)
- **Total Parcels:** 858,312 tax lots across NYC
- **Total Raw Columns:** 108 columns (physical lot dimensions, building areas, zoning capacities, structural age, coordinates, administrative boundaries)
- **SHA-256:** `913a447814b7e8011f074d2fe9ae8080f339cf018a3ef1c099d300eb0e2aeeb1`
- **Join Key:** 10-digit statutory Borough-Block-Lot (BBL) identifier
- **Status:** ACQUIRED, STANDARDIZED, AND INTEGRATED (Phase 02)

### 1.3 Historical Parcel Modifications: NYC DCP PLUTO Change File (`qt5r-nqxp`)
- **Provider:** NYC Department of City Planning (DCP)
- **Local Location:** `data/raw/nyc/pluto/pluto_change_file.csv` (2.85 MB)
- **Total Change Records:** 42,987 parcel modification logs
- **Versions Tracked:** `19v2` through `26v3` (tracking historical modifications to lot area, building area, and zoning)
- **Purpose:** Enforces point-in-time temporal invariance by rolling back parcel alterations certified post-transaction
- **Status:** ACQUIRED AND VERIFIED (Phase 02)

### 1.4 Macroeconomic Context: FRED 30-Year Fixed Mortgage Rate (`MORTGAGE30US`)
- **Provider:** Federal Reserve Bank of St. Louis (FRED) / Freddie Mac PMMS
- **Local Location:** `data/raw/nyc/macro/MORTGAGE30US.csv` (47 KB)
- **Processed Parquet:** `data/processed/nyc/macro/mortgage_rates.parquet` (80 KB)
- **Total Observations:** 2,905 weekly observations (1971 to present)
- **Point-in-Time Join Rule:** Backward ASOF join (`survey_date <= sale_date`). Zero lookahead contamination.
- **Status:** ACQUIRED, STANDARDIZED, AND INTEGRATED (Phase 02)

### 1.5 Legacy Prototype: Ames Housing Dataset
- **Provider:** Dean De Cock (Truman State University)
- **Publication:** *Journal of Statistics Education*, Volume 19, Number 3 (2011)
- **Local Path:** `data/raw/AmesHousing.csv`
- **SHA-256:** `FB12807019D0CA6F647F7668440FD03005B649C7C2A132B0A6FC5CF3F6D1A324`
- **File Size:** ~500 KB
- **Row Count:** 2,930 raw rows (2,925 cleaned rows post `GrLivArea <= 4000` filter)
- **Feature Count:** 80 raw attributes (23 nominal, 23 ordinal, 14 discrete, 20 continuous) + 2 ID columns
- **Geography:** Ames, Story County, Iowa, United States
- **Time Span:** January 2006 – July 2010
- **License / Terms:** Open academic use with citation
- **Status:** ISOLATED AS LEGACY PROTOTYPE (`ames_legacy`). Cannot satisfy primary dataset requirement under Topic 7 brief.

---

## 2. Candidate Primary Data Sources (To be piloted in Phase 01)

### 2.1 NYC Department of Finance — Annualized & Rolling Sales
- **Provider:** New York City Department of Finance (DOF)
- **Official Discovery Page:** https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page
- **Direct Annualized Downloads:** `https://www.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/<year>/<year>_<borough>.xlsx`
- **Coverage:** All 5 boroughs (Manhattan, Bronx, Brooklyn, Queens, Staten Island)
- **Time Span:** 2003 – 2024 (Annualized calendar-year releases); target window: 2019–2024
- **Join Key:** Borough-Block-Lot (BBL) identifier (`boro_code + str(block).zfill(5) + str(lot).zfill(4)`)
- **Attributes:** Borough, Neighborhood, Building Class Category, Tax Class, Block, Lot, Easement, Building Class at Present, Address, Apartment Number, Zip Code, Residential Units, Commercial Units, Total Units, Land Square Feet, Gross Square Feet, Year Built, Tax Class at Time of Sale, Building Class at Time of Sale, Sale Price, Sale Date.
- **Licensing:** Open NYC City data; public domain.
- **Pilot Verification (2024 Staten Island):** Downloaded `2024_staten_island.xlsx` (876 KB); 7,664 sales parsed, 6,089 1–3 family dwellings, 3,711 positive market sales $> \$10,000$.

### 2.2 NYC Department of City Planning — PLUTO & MapPLUTO
- **Provider:** NYC Department of City Planning (DCP)
- **Official Discovery Page:** https://data.cityofnewyork.us/City-Government/Primary-Land-Use-Tax-Lot-Output-PLUTO-/64uk-42ks/about_data
- **Socrata API:** `https://data.cityofnewyork.us/resource/64uk-42ks.json`
- **Coverage:** All tax parcels across New York City (~858,000 tax lots)
- **Join Key:** Borough-Block-Lot (BBL)
- **Attributes:** 85 tax-lot physical and zoning attributes: LotArea, BldgArea, ResArea, ComArea, NumBldgs, NumFloors, UnitsRes, UnitsTotal, LotFront, LotDepth, BldgFront, BldgDepth, LandUse, Easements, ProxCode, LotType, SplitZone, BldgClass, LandUse, OwnerType, OwnerName, HistDist, Landmark, BuiltFAR, ResFAR, CommFAR, FacilFAR, XCoord, YCoord, CD, CT2020, CB2020, Council, ZipCode, Sanborn, TaxMap, AssessLand, AssessTot, etc.
- **Licensing:** Open NYC City data; public domain.
- **Pilot Verification:** Fetched 2,000 parcels via Socrata API; verified 10-digit BBL join to Staten Island sales via DuckDB.

### 2.3 Macroeconomic Context (Federal Reserve Bank of St. Louis FRED / ALFRED)
- **Series:** `MORTGAGE30US` (30-Year Fixed Rate Mortgage Average in the United States)
- **Discovery Page:** https://fred.stlouisfed.org/series/MORTGAGE30US
- **Join Key:** As-of valuation date (lagged to latest publicly published rate preceding sale date)
- **Licensing:** Public economic time series.

---

## 3. Alternative Fallback Source (England & Wales)

### 3.1 HM Land Registry — Price Paid Data
- **Provider:** His Majesty's Land Registry (HMLR), UK Government
- **Discovery Page:** https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads
- **Coverage:** England and Wales residential property sales (1995 – present, ~28 million records)
- **Join Key:** Postcode + primary/secondary address / Unique Property Reference Number (UPRN)
- **Licensing:** Open Government Licence (OGL v3.0).

### 3.2 Domestic Energy Performance Certificates (EPC)
- **Provider:** Ministry of Housing, Communities & Local Government (MHCLG)
- **Discovery Page:** https://get-energy-performance-data.communities.gov.uk/
- **Coverage:** Energy ratings, floor area (m²), room count, building characteristics
- **Licensing:** Non-commercial / open research with terms acceptance.

## Phase 02B source correction

The PLUTO 26v3 data and Change File are provisional audit evidence. The historical baseline uses nine reviewed releases with conservative availability bounds. Phase 02B excludes the latest FRED series pending vintage verification. [Historical release manifest](../reports/phase02b/verified_historical_manifest.csv)

Archived DCP listings yielded exact ZIP URLs, including an 18v1 binary capture dated November 30, 2018. The prioritized recovery manifest is reports/phase02b/MANUAL_DOWNLOAD_REQUIRED.md. Archived pages are availability leads, with separate binary validation and reference-date evidence required.

Historic PLUTO acquisition and publication evidence are tracked in reports/phase02b. Some records carry a month-end README proxy for snapshot reference age. The dated listing or binary capture is recorded independently as conservative availability, with actual publication date unknown. Source-group reference dates are recorded where independently available. Read release and per-source vintages separately.

The final blocker audit independently matched all 30 annualized workbook hashes and reproduced the frozen sales candidates. The 2021 ACS estimates cover 2017–2021 and were released on December 8, 2022. The tract profile uses the NY 2021 Gazetteer with matching 2020 tract identifiers. Use older ACS releases and their geography for archived sales before this release. [Sales reproduction](../reports/phase02b/final_sales_reproduction.json) · [Census sources and hashes](../reports/phase02b/acs2021_source_manifest.csv) · [Dated feature sources](../reports/phase02b/FEATURE_FEASIBILITY.md)

## Phase 02B verified historical feature inputs

The feature matrix uses the nine checksum-verified PLUTO archives and U.S. Census Bureau ACS five-year estimates for 2017–2021. The recorded ACS publication dates are December 6, 2018 for 2017, December 19, 2019 for 2018, December 10, 2020 for 2019, March 17, 2022 for 2020, and December 8, 2022 for 2021. Date-only releases are usable from the next New York midnight. Editions through 2019 use native 2010 tracts. The 2020 and 2021 editions use native 2020 tracts. Population and housing densities use the land area of the matching tract in the same-edition Gazetteer. The manifests provide publisher URLs and hashes for reproducing the local files. [Census historical source files](../reports/phase02b/census_historical_sources.csv) · [Original 2021 table sources](../reports/phase02b/acs2021_source_manifest.csv) · [Census Summary File](https://www.census.gov/programs-surveys/acs/data/summary-file/sequence-based.html)

On NY tax lots with original State Plane coordinates, transform the documented EPSG:2263 coordinates to WGS84. A valid native WGS84 pair can supply a fallback. Use the source-group dates in the provenance ledger to assess dynamic building and zoning fields. The missing 18v1 zoning date and older 22v1 data in part of 2024 remain explicit. Modern GIS amenities and mortgage series stay outside the feasible feature set pending better historical evidence. [PLUTO archive manifest](../reports/phase02b/validated_local_archives.json) · [Source dates](../reports/phase02b/documented_source_vintages.csv) · [Per-feature sources](../reports/phase02b/feature_availability_contract.csv)

Phase 03 independently replayed the Phase 02B historical and feature evidence. It reused the existing NYC DOF, dated PLUTO and native-vintage ACS sources. The run restored only missing checksum-verified ACS files. No new source was admitted to the modelling dataset. The versioned schema and dependency ledger are in reports/phase03.
