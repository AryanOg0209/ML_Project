# Phase 09 Analysis B — Detailed Visualization Diagnostics

All figures were generated without reading `2023` or `2024` partitions (`protected_targets_opened = false`) and reconciled with backing tables in [`viz_manifest.csv`](viz_manifest.csv).

## Key Empirical Visual Findings

1. **Right-Skewed Target & Inter-Year Shift ([`price_and_log_distributions.png`](figures/price_and_log_distributions.png))**:
   - Nominal sale prices span `$10,000` to `$87,400,000`, concentrating around medians **`$740,000`** (`2019–2021` train) and **`$850,000`** (`2022` validation), justifying log/Box-Cox transformations while visualizing right-shift across the entire support.
2. **COVID Shock & Post-2020 Boom ([`temporal_and_seasonal_trends.png`](figures/temporal_and_seasonal_trends.png), [`temporal_monthly_stats.csv`](temporal_monthly_stats.csv))**:
   - Transaction volume contracted sharply during Spring 2020 (`2020-04 = 776` sales vs `2021-08 = 2,380` peak), followed by rapid median appreciation (`$670,000` in `2019-08` to `$875,000` in `2022-07`), directly driving negative baseline dollar bias (`-6%` to `-14%`) prior to post-hoc calibration.
3. **Geography Drives Both Level & Error Clustering ([`nyc_spatial_price_and_error_map.png`](figures/nyc_spatial_price_and_error_map.png))**:
   - Hexbin visualization over `22,390` `2022` homes recovers NYC's spatial price gradient cleanly (`log10` `$7.0+` in Manhattan vs `$5.6–$6.0` in outer Bronx/Staten Island). The `huber_log_stack_top5` spatial error panel shows near-zero mean log bias (`+0.0226` overall) alongside systematic upper-tier negative errors in Manhattan (`mean log_error < -0.25`) and sparse lower-price positive errors.
4. **Linear Instability vs. Tree Concordance ([`predicted_vs_actual_grid.png`](figures/predicted_vs_actual_grid.png))**:
   - Across `6,000` sampled `2022` houses on `log10` axes, `huber_log_stack_top5` (`RMSLE = 0.4319`, `R² = 0.6809`, `MdAPE = 12.33%`) tightens scatter dispersion around `y = x` compared to `single_gbm` (`0.4354`, `0.6406`), `forest` (`0.4412`, `0.6394`), `catboost` (`0.4428`, `0.6052`), `tree` (`0.4688`, `0.5020`), and `ridge` (`0.4666`, `0.4085` after cap clipping).
5. **Scale-Dependent Heteroscedasticity ([`residuals_and_heteroscedasticity.png`](figures/residuals_and_heteroscedasticity.png), [`heteroscedasticity_stats.csv`](heteroscedasticity_stats.csv))**:
   - Spearman correlation between `|dollar_error|` and `log1p(predicted)` is strong (`r = 0.4116` for `huber_log_stack_top5`, `0.4137` `gbm`, `0.3743` `ridge`; `p = 0.0`), demonstrating severe raw-USD heteroscedasticity. Operating in log space cuts Spearman slope to `r = 0.1223` (`gbm = 0.1129`, `ridge = 0.0695`), leaving subtle U/tilt curvature across deciles: positive bias at low predictions (`Q1`) turning negative (`-0.25` to `-0.35`) in the upper decile.
6. **Latent Feature Projections ([`latent_projection_pca_tsne.png`](figures/latent_projection_pca_tsne.png))**:
   - **PCA**: Training-fitted 2D PCA explains `30.93%` of encoded feature variance on `2022`.
   - **t-SNE (`n = 3,000`, `perplexity = 30`, `seed = 42`, development-only)**: Visualizes distinct borough/density neighborhoods as a strictly non-supervised, non-predictive manifold check; global inter-cluster distances are non-metric and never used for feature engineering or modeling.
