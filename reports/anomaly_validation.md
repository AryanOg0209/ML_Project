# Phase 11 price discrepancy validation

The recorded sale amount or asking price is passed separately after valuation. A directional flag requires both crossing the interval and a signed gap above 10% of the point estimate. Warnings suppress directional flags. Gap percentages divide the difference by the estimate and the rank statistic divides the absolute log1p residual by the corresponding log-scale interval half width. An asking price remains a separate comparison type.

| Mode | 2023 Q4 slice | Rows | Potentially above | Potentially below | Review required | Median observed minus estimate |
|---|---|---:|---:|---:|---:|---:|
| full | overall | 4,361 | 211 | 544 | 201 | $-6,673 |
| full | low_25k_or_less | 9 | 0 | 9 | 0 | $-706,849 |
| full | luxury_over_2m | 205 | 68 | 4 | 59 | $597,153 |
| limited | overall | 4,361 | 411 | 427 | 37 | $55,421 |
| limited | low_25k_or_less | 9 | 0 | 9 | 0 | $-659,926 |
| limited | luxury_over_2m | 205 | 111 | 5 | 16 | $797,174 |

Earlier development injections use 40% and 175% of the point estimate to exercise each direction, with a no-gap control. These are synthetic threshold tests. The real outcomes are residuals rather than independently labeled mispricing observations. Precision and recall for actual misvaluation cannot be determined. The tail context review examines the largest discrepancies in two price bands with earlier documented comparable sales where available. Parcel identities and individual recorded prices from the protected period are kept out of the report. Property-type scope alone does not establish an arm's-length transaction. Low-price cases may reflect unusual terms. Luxury estimates can undershoot even in supported boroughs. [Alert and injection evidence](phase11/anomaly_diagnostics.csv) · [Tail context review](phase11/tail_context_review.json)
