# EDA summary — Ames Housing

- Raw shape: **2930 rows × 82 columns**
- Numeric predictors: 36, categorical predictors: 43
- Target `SalePrice`: mean $180,796, median $160,000, min $12,789, max $755,000, skew 1.74 (log skew -0.01)
- **27 columns have missing values.** Most (Pool QC 100%, Misc Feature, Alley, Fence, Fireplace Qu, Garage*, Bsmt*) mean *the house has no such feature*, so they become 'None' or 0. `Lot Frontage` (17%) is truly unknown, so it's imputed with the training median.
- Strongest numeric correlates of log price: `QualxArea` (0.84), `OverallQual` (0.83), `TotalSF` (0.82), `GrLivArea` (0.71), `ExterQual` (0.69), `GarageCars` (0.67)
- **Outliers:** 5 houses have more than 4,000 sq ft of living area. Several are partial sales at very low prices, so they're removed (recommended by De Cock, 2011).
- Most skewed numeric features: `MiscVal` (22.2), `PoolArea` (18.7), `PoolQC` (18.0), `HasPool` (16.2), `LotArea` (13.2). Tree models don't care about skew. Linear models get standardized inputs.
- Categorical cardinality ranges from 2 to 28 (`Neighborhood`). We one-hot encode them and group levels with fewer than 10 rows into an 'infrequent' bucket.
- 19 ordinal quality/condition scales (Ex > Gd > TA > Fa > Po) are mapped to integers to keep their order.

**After cleaning:** 2925 rows × 89 features (65 numeric, 24 categorical). Stratified 80/20 split by price quintile.
