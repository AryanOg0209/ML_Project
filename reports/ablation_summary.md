# Analysis A: feature ablation & PCA

Setup: every model is refit with its tuned hyperparameters on the same stratified 60,000-row training sample and scored on the 2024-25 test period.
## Which feature groups matter (drop one group at a time)
| Group removed | mean % change in RMSLE |
|---|---|
| Market level (past sales) | +5.6% |
| Property | +4.4% |
| Repeat sale | +1.0% |
| Building & lot (PLUTO) | +0.5% |
| Location | +0.3% |
| Neighbourhood (ACS + crime) | -0.2% |
| Macro & calendar | -0.5% |

- Removing **Market level (past sales)** hurts most (+5.6% RMSLE on average), followed by **Property**.
- Groups with near-zero or negative change are **redundant given the others**, not useless. Location information is carried three ways (coordinates, past-sales levels, Census tract), so removing any one of them is partly compensated by the rest.
## PCA
- 95% of the variance of the 197 preprocessed columns is captured by **67 components**.
- Decision Tree: best with PCA 0.4761 (20 PCs) vs 0.4211 without.
- LightGBM: best with PCA 0.4061 (50 PCs) vs 0.3738 without.
- Random Forest: best with PCA 0.4214 (50 PCs) vs 0.3860 without.
- Ridge: best with PCA 0.4108 (100 PCs) vs 0.4108 without.
- PCA helps or is neutral for the linear model, because it removes multicollinearity. It **hurts tree models**: rotating the features destroys the meaningful, axis-aligned splits trees rely on ("floor area > 2,000"), and the components mix units.
## Feature selection
- The top 3 features by gain: bldg_logprice, lvl_zip_logprice, lvl_nbhd_logprice.
- Boosting reaches most of its accuracy with the top 20 features. Ridge needs more features because each one adds only a linear effect.
- The single-tree and bagging models do slightly better with the top 40 than with all features: fewer noisy features means less variance for high-variance learners.
## Redundancy between groups
- On its own, the Location group gives LightGBM an RMSLE of 0.476, far better than the neighbourhood-median baseline. Yet removing it from the full model changes RMSLE by only +0.3%. Location is genuinely important, but the past-sales price levels already encode it. That's why drop-one-group and single-group results must be read together.
