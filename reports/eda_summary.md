# Exploratory data analysis

## The data
- **485,151 residential sales**, Jan 2016 to Dec 2025, all 5 boroughs. 46% houses (1-3 family), 27% condos, 27% co-ops.
- **Target:** sale price. Skew 18.2 on the raw scale, 0.50 after a log. We model log price so errors are relative, and report metrics in dollars too.
- Median price rose from $585,000 (2016) to $835,000 (2025), with a COVID volume collapse in Q2 2020 and a 2021 boom.
## Key patterns
- **Location dominates:** the strongest single correlate is the past-sales neighbourhood level (r = 0.78). Price falls with distance to Midtown and rises with tract income and degree share.
- **Property type matters:** co-ops trade far below condos in the same area. Co-ops are shares in a corporation, often with income caps and sublet rules.
- **Seasonality is mild:** volume peaks in summer, and prices vary by only a few percent across the year.
- **Multicollinearity:** 26 features have VIF > 10. Building areas and unit counts move together, as do the three price levels (borough, neighbourhood, zip). Ridge handles this with its L2 penalty, PCA removes it by construction, and trees are unaffected for prediction but split importance between correlated features. That's why we read importance by feature group.
## Missingness is informative, not random
- Unit floor area is **never** recorded for co-ops and condos (100% missing), but is for 99% of houses. We don't impute it for apartments. A missing indicator marks it, and the building's average unit size from PLUTO stands in.
- Unit counts stop being recorded for co-ops from 2019, a registry change, so their missingness depends on the year.
- 82% of sales have no earlier sale in the data. That's expected, because most units sell less than once a decade.
