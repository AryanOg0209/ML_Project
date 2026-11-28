# Analysis F — Interpretability findings

- **F1 Permutation importance:** the top features by average rank are `QualxArea`, `TotalSF`, `HouseAge`, `LotArea`, `OverallCond`, `YearBuilt`. Average Spearman agreement of importance rankings between models: 0.57.
- **F2 SHAP:** top feature per model (share of total |SHAP|): Ridge (baseline): `OverallQual` (8%); Decision Tree: `QualxArea` (50%); Random Forest: `QualxArea` (16%); Gradient Boosting: `TotalSF` (7%); XGBoost: `QualxArea` (22%); LightGBM: `QualxArea` (19%); CatBoost: `QualxArea` (14%). Top-5 features hold 20% to 68% of total attribution, depending on the model. The single Decision Tree concentrates the most on one feature. Ensembles and Ridge spread attribution more widely.
- **F4 Partial dependence** (average predicted price from the lowest to the highest grid value, CatBoost):
  - `OverallQual` 1→10: $109,440 → $247,327 (+126%); Decision Tree +500%
  - `GrLivArea` 600→3500: $170,884 → $261,909 (+53%); Decision Tree +130%
  - `YearBuilt` 1880→2010: $187,058 → $228,949 (+22%); Decision Tree +5%
  - `GarageCars` 0→4: $208,746 → $219,037 (+5%); Decision Tree +1%
  - Quality and living area move the price the most. Changing `GarageCars` alone barely matters because `GarageArea` (held fixed) already carries that information, which shows correlated features sharing credit. The Decision Tree curves are coarse step functions and, for quality and area, react much more strongly than the smoother ensembles.
