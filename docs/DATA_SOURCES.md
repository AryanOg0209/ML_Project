# CasaCast — Data Sources & Provenance Registry

This registry records every external data source evaluated, piloted, or integrated into the CasaCast valuation project, including licensing terms, collection methods, and point-in-time join keys.

---

## 1. Active Datasets

### 1.1 Legacy Prototype: Ames Housing Dataset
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
- **Rolling Sales Page:** https://www.nyc.gov/site/finance/property/property-rolling-sales-data.page
- **Coverage:** All 5 boroughs (Manhattan, Bronx, Brooklyn, Queens, Staten Island)
- **Time Span:** 2003 – 2024 (Annualized calendar-year releases)
- **Join Key:** Borough-Block-Lot (BBL) identifier
- **Attributes:** Borough, Neighborhood, Building Class Category, Tax Class, Block, Lot, Easement, Building Class at Sale, Address, Apartment Number, Zip Code, Residential Units, Commercial Units, Total Units, Land Square Feet, Gross Square Feet, Year Built, Tax Class at Sale, Building Class at Sale, Sale Price, Sale Date.
- **Licensing:** Open NYC City data; public domain.

### 2.2 NYC Department of City Planning — PLUTO & MapPLUTO
- **Provider:** NYC Department of City Planning (DCP)
- **Official Discovery Page:** https://data.cityofnewyork.us/City-Government/Primary-Land-Use-Tax-Lot-Output-PLUTO-/64uk-42ks/about_data
- **Archive Page:** https://www.nyc.gov/content/planning/pages/resources/datasets/mappluto-pluto-change
- **Coverage:** All tax parcels across New York City
- **Join Key:** Borough-Block-Lot (BBL)
- **Attributes:** 80+ tax-lot physical and zoning attributes: LotArea, BldgArea, ResArea, ComArea, NumBldgs, NumFloors, UnitsRes, UnitsTotal, LotFront, LotDepth, BldgFront, BldgDepth, LandUse, Easements, ProxCode, LotType, SplitZone, BldgClass, LandUse, OwnerType, OwnerName, HistDist, Landmark, BuiltFAR, ResFAR, CommFAR, FacilFAR, XCoord, YCoord, CD, CT2020, CB2020, Council, ZipCode, Sanborn, TaxMap, Sanborn, AssessLand, AssessTot, etc.
- **Licensing:** Open NYC City data; public domain.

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
