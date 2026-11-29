# Analysis F: interpretability

## What drives predictions
- By feature group (mean SHAP share across tree models): **Market level (past sales)** 53%, **Property** 17%, **Building & lot (PLUTO)** 12%, **Neighbourhood (ACS + crime)** 7%, **Location** 7%, **Repeat sale** 2%, **Macro & calendar** 1%.
- Top individual features: Neighbourhood price level, Earlier sales in this building, Zip-code price level, Avg unit size in building, Floor area, Building vs neighbourhood level.
- Location is by far the strongest driver, through three channels: past-sales price levels, coordinates and distance to Midtown, and Census tract income and education. That matches the brief: "location is the single strongest driver of price".
- Permutation importance by group (all learned models, figure `interp_permutation_groups`) gives the same ranking for every model family. That agreement is what makes the explanation trustworthy.
## Economic sanity check (partial dependence)
| Feature | Expected | Observed (left to right end of grid) | Sensible? |
|---|---|---|---|
| Floor area (sq ft), houses | + (bigger homes cost more) | CatBoost: +37%, Decision Tree: +28%, LightGBM: +34%, Random Forest: +26%, Ridge: +75% | ✓ |
| Building age (years) | ? (new construction premium, but pre-war charm in NYC) | CatBoost: -14%, Decision Tree: -1%, LightGBM: -14%, Random Forest: -3%, Ridge: -10% | ✓ |
| Distance to Midtown (km) | - (access to jobs (bid-rent theory)) | CatBoost: -12%, Decision Tree: -9%, LightGBM: -9%, Random Forest: -3%, Ridge: -4% | ✓ |
| 30-yr mortgage rate (%) | - (higher rates reduce what buyers can borrow) | CatBoost: +0%, Decision Tree: +1%, LightGBM: +1%, Random Forest: +1%, Ridge: +2% | partly |

- Floor area raises house prices with diminishing returns, as hedonic theory predicts.
- Price falls with distance from Midtown, but only modestly *once the neighbourhood price level is known*. Partial dependence measures the effect holding every other feature fixed, and the past-sales levels already encode most of what location means. Remove the market-level group and distance becomes far more important (see Analysis A). That's a correlated-features effect, not a contradiction.
- The mortgage-rate effect is the least clean. In this sample, rates rose in 2022-23 while nominal prices kept climbing, so time trend and rates are confounded. That's a limitation worth stating: the model learns correlation, not causation.
- Tree models produce step-shaped dependence and stay flat outside the training range, while Ridge is smooth but assumes a constant elasticity.
