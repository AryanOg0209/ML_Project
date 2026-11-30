# Phase 09 Visualization Summary (Analysis B)

All plots generated strictly from verified development data (`2019–2021` training `n = 50,906`, `2022` frozen validation `n = 22,393`) with `2023` calibration and `2024` final-test partitions unopened (`protected_targets_opened = false`). Complete image inventory and CSV reconciliation sit in [`viz_manifest.csv`](phase09/viz_manifest.csv).

## Summary of Visual Diagnostics

1. **Actual & Log Target Distributions** ([`price_and_log_distributions.png`](phase09/figures/price_and_log_distributions.png), backing CSV [`temporal_monthly_stats.csv`](phase09/temporal_monthly_stats.csv))
   - Confirms pronounced right-skew (`$10k–$87.4M`) and upward market drift from `2019–2021` training (median **`$740,000`**) to `2022` validation (median **`$850,000`**).
2. **Temporal Volume, Appreciation & Seasonality** ([`temporal_and_seasonal_trends.png`](phase09/figures/temporal_and_seasonal_trends.png), backing CSV [`temporal_monthly_stats.csv`](phase09/temporal_monthly_stats.csv))
   - Exposes the Spring 2020 COVID volume trough (`2020-04: 776` sales vs `2021-08: 2,380` peak) alongside sustained price growth (`2019-08` median `$670,000` -> `2022-07` peak `$875,000`).
3. **NYC Spatial Price Gradient & Residual Surface** ([`nyc_spatial_price_and_error_map.png`](phase09/figures/nyc_spatial_price_and_error_map.png), backing CSV [`segment_errors.csv`](segment_errors.csv))
   - Hexbin maps across `22,390` in-bounds `2022` parcels capture the Manhattan/Brownstone-Brooklyn premium alongside negative log residuals in ultra-high-price corridors and localized positive residuals in lower-priced parcels (`mean log_error = +0.0226`).
4. **Predicted vs. Actual Multi-Model Comparison** ([`predicted_vs_actual_grid.png`](phase09/figures/predicted_vs_actual_grid.png), backing CSV [`segment_errors.csv`](segment_errors.csv))
   - Compares `ridge`, `tree`, `forest`, `gbm`, `catboost`, and provisional `huber_log_stack_top5` (`6,000` seeded sample points on `log10` axes), visually contrasting tree stability against linear tail dispersion and `tree` step-function quantization.
5. **Residuals & Heteroscedasticity Quantification** ([`residuals_and_heteroscedasticity.png`](phase09/figures/residuals_and_heteroscedasticity.png), backing CSV [`heteroscedasticity_stats.csv`](phase09/heteroscedasticity_stats.csv))
   - Dollar error magnitude rises steeply with predicted tier (`Spearman r(|dollar_err|, fitted) = 0.412` for `huber_log_stack_top5`, `0.414` `gbm`, `0.374` `ridge`, all `p = 0.0`), whereas log-scale modeling cuts heteroscedasticity by ~3.4x (`Spearman r(|log_err|, fitted) = 0.122`, `0.113`, `0.070`), though signed decile drift confirms lower-tier overprediction vs upper-tier underprediction prior to Phase 11 calibration.
6. **Training-Fitted PCA & Sampled Exploratory t-SNE** ([`latent_projection_pca_tsne.png`](phase09/figures/latent_projection_pca_tsne.png), backing CSV [`pca_scree.csv`](phase07/pca_scree.csv))
   - Training-fitted 2D PCA retains `30.93%` variance on `2022`. Sampled development-only t-SNE (`n = 3,000`, `perplexity = 30`, `seed = 42`) is strictly exploratory/non-supervised, revealing borough & housing-type clusters without claiming global Euclidean inter-cluster distances.
7. **Feature Ablation & MI Selection Curves** ([`ablation_and_selection_curves.png`](phase09/figures/ablation_and_selection_curves.png), backing CSVs [`ablation_groups.csv`](ablation_groups.csv), [`feature_selection.csv`](feature_selection.csv))
   - Visualizes domain group removal impact alongside train-only Mutual Information `k = 3..59` curves and `k = 35` re-tuned checkpoints.
