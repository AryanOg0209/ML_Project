# Dataset validation

## Verdict per requirement

| Check | Result | Detail |
|---|---|---|
| At least 100,000 records | **PASS** | 485,151 cleaned residential sales |
| Each split is large | **PASS** | train 357,142 / val 41,478 / test 86,531 |
| 50+ modelling features | **PASS** | 95 features in 7 groups from 6 sources |
| Features come from merged sources, not only the raw file | **PASS** | 50 of 95 come from joins or engineering |
| Genuine registry / government source | **PASS** | NYC Department of Finance deed records |
| All years represented | **PASS** | 2016: 51,750, 2017: 54,062, 2018: 50,635, 2019: 47,584, 2020: 37,111, 2021: 60,190, 2022: 55,810, 2023: 41,478, 2024: 42,169, 2025: 44,362 |
| All 5 boroughs represented | **PASS** | Queens: 151,000, Manhattan: 124,388, Brooklyn: 120,281, Staten Island: 50,958, Bronx: 38,524 |
| All property types represented | **PASS** | House: 221,858, Condo: 133,058, Co-op: 130,235 |
| No duplicate unit-date records remain | **PASS** | 0 duplicates |
| No non-market prices remain | **PASS** | min $10,000, median $715,000, max $239,958,219 |
| Join coverage: Coordinates | **PASS** | 100.0% |
| Join coverage: PLUTO lot | **PASS** | 100.0% |
| Join coverage: ACS tract | **PASS** | 99.5% |
| Join coverage: Crime precinct | **PASS** | 98.7% |
| Join coverage: Macro series | **PASS** | 100.0% |
| Join coverage: Neighbourhood level | **PASS** | 99.2% |
| No near-perfect single-feature predictor (|r| < 0.95) | **PASS** | strongest: bldg_logprice r=0.87 |
| Past-sales features frozen after training period | **PASS** | max distinct values per neighbourhood-type after 2022-12: 1 |
| Repeat sales across splits are detected and used safely | **PASS** | 21.2% of val/test sales are units that also sold in training. Their previous price is an allowed, time-aware feature, and their error is reported separately |
| Target skew handled | **PASS** | skew of price 18.2 -> skew of log price 0.50 |

## Sources

| Source | Type | Contributes |
|---|---|---|
| NYC Dept. of Finance - Rolling Sales (citywide annualized, 2016-2025) | Government registry | Transactions, target, unit class, units, areas, year built, coordinates, tract |
| NYC Dept. of City Planning - PLUTO | Government (municipal land-use/parcel file) | Lot and building characteristics, zoning, FAR, historic district |
| US Census Bureau - ACS 2017-2021 5-year (tract) | National statistics office | Income, home value, rent, education, poverty, vacancy, tenure, commute |
| MTA - Subway stations | State transit agency | Distance to subway, stations within 800 m |
| NYPD - Complaint data | City police department | Prior-year complaints per precinct |
| FRED (St. Louis Fed): Freddie Mac PMMS, BLS CPI and unemployment, S&P Case-Shiller NY | Central bank / official statistics | Mortgage rate, inflation, unemployment, price index |

## Features per group

| Group | # | Features |
|---|---|---|
| Property | 17 | class_name, ptype, tax_class_at_time_of_sale, residential_units, commercial_units, total_units, land_square_feet, gross_square_feet, sqft_per_unit, gross_sqft_missing, year_built, building_age, years_since_alteration, was_altered, unit_floor, unit_floor_share, is_penthouse |
| Building & lot (PLUTO) | 30 | p_lotarea, p_bldgarea, p_resarea, p_comarea, p_numbldgs, p_numfloors, p_unitsres, p_unitstotal, p_lotfront, p_lotdepth, p_bldgfront, p_bldgdepth, p_builtfar, p_residfar, p_commfar, p_facilfar, lot_coverage, far_utilisation, bldg_avg_unit_sqft, res_share_of_bldg, mixed_use, in_historic_district, is_landmark, zoning_family, bldgclass_letter, p_landuse, p_proxcode, p_irrlotcode, p_lottype, p_bsmtcode |
| Location | 8 | borough_name, latitude, longitude, dist_subway_m, subway_within_800m, dist_midtown_km, dist_downtown_km, bearing_from_midtown |
| Neighbourhood (ACS + crime) | 14 | acs_population, acs_median_age, acs_median_income, acs_median_home_value, acs_median_rent, acs_owner_share, acs_vacancy_rate, acs_bachelor_plus, acs_poverty_rate, acs_unemployment, acs_median_year_built, acs_long_commute_share, acs_pop_per_lot_area, log_crime_prev_year |
| Market level (past sales) | 9 | lvl_boro_logprice, lvl_nbhd_logprice, lvl_nbhd_count, lvl_zip_logprice, lvl_zip_count, nbhd_house_logppsf, bldg_logprice, bldg_prior_sales, bldg_vs_nbhd |
| Repeat sale | 4 | prev_sale_logprice, years_since_prev_sale, n_prior_sales, is_repeat_sale |
| Macro & calendar | 13 | macro_mortgage30us, macro_mortgage_change_12m, macro_cpiaucsl, macro_cpiaucsl_yoy, macro_nyur, macro_nyxrsa, macro_nyxrsa_yoy, macro_fedfunds, sale_year, sale_month, sale_quarter, months_since_2016, covid_period |

## Cleaning log

| step                                        |   rows_before |   rows_after |   removed | note                                        |
|:--------------------------------------------|--------------:|-------------:|----------:|:--------------------------------------------|
| keep single-property residential classes    |        845607 |       729047 |    116560 | 01, 02, 03, 04, 09, 10, 12, 13, 15, 17      |
| exact duplicate rows                        |        729047 |       727053 |      1994 | nan                                         |
| non-market transfers (price < $10k)         |        727053 |       503100 |    223953 | $0 deeds, family transfers                  |
| bulk / portfolio sales (shared deed price)  |        503100 |       491690 |     11410 | same block, date and price on >1 unit       |
| portfolio sales across blocks               |        491690 |       491145 |       545 | non-round or >= $5M price shared by >1 unit |
| same unit sold twice on the same day        |        491145 |       489308 |      1837 | nan                                         |
| non-market: price < 15% of prior nbhd level |        489308 |       485247 |      4061 | luxury tail is NOT trimmed                  |
| whole-building deeds under apartment class  |        485247 |       485151 |        96 | no unit label and > 10x nbhd level          |

## Missingness (top 20 features)

|                        | share missing   |
|:-----------------------|:----------------|
| prev_sale_logprice     | 81.7%           |
| years_since_prev_sale  | 81.7%           |
| years_since_alteration | 77.9%           |
| unit_floor_share       | 61.1%           |
| unit_floor             | 60.0%           |
| sqft_per_unit          | 54.6%           |
| gross_square_feet      | 54.6%           |
| land_square_feet       | 54.5%           |
| bldg_vs_nbhd           | 43.8%           |
| bldg_logprice          | 43.6%           |
| commercial_units       | 33.3%           |
| residential_units      | 19.7%           |
| total_units            | 19.7%           |
| nbhd_house_logppsf     | 6.0%            |
| acs_median_home_value  | 2.7%            |
| p_numfloors            | 2.3%            |
| far_utilisation        | 1.9%            |
| bldg_avg_unit_sqft     | 1.6%            |
| acs_median_rent        | 1.5%            |
| log_crime_prev_year    | 1.3%            |

## Rows per year x property type

| sale_date   |   Co-op |   Condo |   House |    All |
|:------------|--------:|--------:|--------:|-------:|
| 2016        |   14166 |   12974 |   24610 |  51750 |
| 2017        |   14088 |   14330 |   25644 |  54062 |
| 2018        |   13205 |   12487 |   24943 |  50635 |
| 2019        |   12460 |   12150 |   22974 |  47584 |
| 2020        |    9260 |    9468 |   18383 |  37111 |
| 2021        |   15781 |   18300 |   26109 |  60190 |
| 2022        |   15486 |   16755 |   23569 |  55810 |
| 2023        |   11861 |   11627 |   17990 |  41478 |
| 2024        |   11707 |   11901 |   18561 |  42169 |
| 2025        |   12221 |   13066 |   19075 |  44362 |
| All         |  130235 |  133058 |  221858 | 485151 |
