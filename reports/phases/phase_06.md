# Phase 06 baselines and evaluation

The gate depends on Phase 05 checkpoint d3c2b49. Every model uses the same five expanding folds. Six models each produce 34,201 expanding-window OOF predictions and a separate 22,393 predictions on frozen 2022 development validation, using the 50,906 active historical training records for that fit.

- Global mean and median use nominal dollar prices from the corresponding training set.
- Local median uses a 1.2 km approximate radius on historically verified parcel centroids, restricted to the query's borough and property type. It requires five eligible references, then falls back through borough and type, borough, property type and global prior comparables. Sparse global support uses the observed prior global median. With no usable history, the fallback is a fixed USD 500,000 constant.
- Comparable sales refine that local pool using same-type building area ratios within a factor of two and a distance penalty for the log area difference. They take the median of at most 15 nearest candidates, with the same minimum support and fallback as local median.
- ACRIS reference availability is strictly before the queried day, within the fold training IDs, and excludes the query's parcel. The source covers four boroughs. Verified Staten Island transactions stay in evaluation and can exercise broader historical fallbacks.
- Raw-dollar OLS uses lot area, building area, construction year, centroid coordinates and building class. Construction year is in the verified feature roster. The derived age is excluded there as near-duplicate information. The full Ridge baseline fits alpha 10 to the 59-field matrix and training-only Box-Cox target.

The cache stores scores and private labeled predictions by partition and fold, with input digests, aligned IDs and per-file digests. The evaluator verifies actuals against the Phase 03 development anchors. It reports [pooled metrics](../baseline_benchmark.csv) and [diagnostics](../phase06) using the [frozen metrics policy](../metrics_definition.md).

```text
python -m src.cli baseline
python -m src.cli evaluate --partition development
python -m pytest -q -p no:cacheprovider
```

## Actual findings

| Model | Five-fold OOF RMSLE | Independent 2022 RMSLE |
| --- | ---: | ---: |
| Full Ridge | 0.42250 | 0.47239 |
| Comparable sales | 0.43024 | 0.46215 |
| Local median | 0.44288 | 0.47796 |
| Global mean | 0.60095 | 0.62038 |
| Global median | 0.59912 | 0.63716 |
| Core OLS | 0.81083 | 0.88362 |

Comparable sales improved both RMSLE and dollar errors over the local median. Compared with Ridge, comparables had higher OOF RMSLE by 0.00775 (paired week interval 0.00424 to 0.01111) and lower 2022 RMSLE by 0.01024 (interval -0.02570 to -0.00110). Comparable sales also had lower pooled dollar MAE on both cohorts. A ranking reversal across the two development windows limits any claim of stable superiority.

A negative Box-Cox power can make inversion very steep near the upper transformed endpoint. One 2022 Ridge forecast was about USD 130.2 billion. A train-only upper bound at the maximum legitimate training price altered one held-out forecast and one earlier OOF forecast. It reduced 2022 Ridge RMSLE to 0.46673 and dollar RMSE from USD 870.2 million to USD 963,797. Comparable sales retained lower 2022 RMSLE. The guard changes forecasts only. Preserve all labels and score valid extreme sales above the bound. Carry the same guard into common Phase 07 model fits and retain uncapped Phase 06 scores for audit. [Bound sensitivity](../phase06/inverse_risk.csv)

The shared historical calculations took 7.62 to 14.29 seconds per OOF fold and 54.76 seconds for the frozen 2022 holdout. The resource report distinguishes the actual evaluation process peak, private cache size and the unavailable baseline-fit peak.
