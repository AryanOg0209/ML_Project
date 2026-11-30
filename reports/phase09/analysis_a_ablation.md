# Phase 09 Analysis A — Feature Ablation & Selection Report

**Partition Scope:** Exclusively `2019–2021` expanding OOF (`n = 34,201`, nested `n = 24,608`) and frozen `2022` validation (`n = 22,393`). `protected_targets_opened = false`.

## 1. Domain Group Registry, Dependency Graph & Schema Completeness

All 59 canonical predictors ([`canonical_schema.csv`](../../data/processed/nyc/phase03/verified_v1/canonical_schema.csv)) map uniquely into 7 semantic domain groups:

- `size_and_units` (`9` raw): `lotarea`, `bldgarea`, `residential_floor_share`, `lotfront`, `lotdepth`, `bldgfront`, `bldgdepth`, `unitsres`, `comarea`
- `structure_and_age` (`8` raw): `numbldgs`, `numfloors`, `yearbuilt`, `bldgclass`, `proxcode`, `irrlotcode`, `lottype`, `bsmtcode`
- `zoning` (`7`): `zonedist1`, `landuse`, `residfar`, `commfar`, `facilfar`, `splitzone`, `special_zoning_district`
- `location_coords` (`2`): `latitude`, `longitude`
- `acs_tract_context` (`29`): all Census B-table tract shares/densities (`tract_*`)
- `sale_time` (`1`): `valuation_month`
- `engineered_ratios` (`3`): `building_area_per_unit = bldgarea/unitsres`, `land_area_per_unit = lotarea/unitsres`, `building_area_per_floor = bldgarea/numfloors`

**Transitive Removal Enforcement:** Removing `size_and_units` transitively strips **all 3** engineered ratios (`47` features remaining); removing `structure_and_age` removes `numfloors` and transitively strips `building_area_per_floor` (`50` features remaining). See [`dependency_graph.csv`](dependency_graph.csv).

**Explicitly Absent Groups (`N/A`):** As established in Phases 02B/03/06, four common literature groups are absent from the safe 59-column NYC contract: (1) interior `quality_and_condition` grades (not published by DOF/PLUTO), (2) `macroeconomic` mortgage rates (excluded in Phase 02B pending complete vintage revision logs), (3) `amenities_poi` (deferred GIS layers), and (4) `neighborhood_price_aggregates` (intentionally excluded from the common-input pipeline in Phase 06).

## 2. Leave-One-Group-Out & Group-Only Results (`2022` Val & OOF)

Key results from [`ablation_groups.csv`](../ablation_groups.csv) and 1,000-week paired bootstrap intervals in [`ablation_paired_intervals.csv`](ablation_paired_intervals.csv):

| Condition (Kept Cols) | Ridge 2022 RMSLE (`Δ`) | LightGBM 2022 RMSLE (`Δ`) | CatBoost 2022 RMSLE (`Δ`) | GBM 2022 RMSLE (`Δ`) | `huber_log_stack_top5` 2022 (`Δ`) | `huber_log_stack_boost3` 2022 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`full_59` (59)** | `0.4666` (`0.0000`) | `0.4421` (`0.0000`) | `0.4428` (`0.0000`) | `0.4354` (`0.0000`) | `0.4319` (`0.0000`) | `0.4354` |
| `minus_size_and_units` (47, +3 dep) | `0.4831` (`+0.0165*`) | `0.4551` (`+0.0130*`) | `0.4558` (`+0.0130*`) | `0.4507` (`+0.0153*`) | — | `0.4480` |
| `minus_structure_and_age` (50, +1 dep) | `0.4679` (`+0.0013*`) | `0.4427` (`+0.0006`) | `0.4424` (`-0.0004`) | — | — | `0.4359` |
| `minus_zoning` (52) | `0.4720` (`+0.0054*`) | `0.4426` (`+0.0006`) | `0.4439` (`+0.0011*`) | `0.4360` (`+0.0007`) | — | `0.4351` |
| `minus_location_coords` (57) | `0.4668` (`+0.0002`) | `0.4520` (`+0.0099*`) | `0.4515` (`+0.0087*`) | `0.4462` (`+0.0109*`) | — | `0.4458` |
| **`minus_acs_tract_context` (30)** | **`0.5010` (`+0.0344*`)** | `0.4441` (`+0.0020*`) | `0.4441` (`+0.0013`) | `0.4359` (`+0.0006`) | **`0.4305` (`-0.0014`)** | **`0.4328*`** |
| **`minus_location_and_acs` (28)** | `0.5014` (`+0.0348*`) | `0.4863` (`+0.0443*`) | `0.4865` (`+0.0437*`) | `0.4786` (`+0.0432*`) | — | `0.4759` |
| `minus_engineered_ratios` (56) | `0.4671` (`+0.0005*`) | `0.4419` (`-0.0002`) | `0.4425` (`-0.0002`) | `0.4364` (`+0.0011*`) | `0.4326` (`+0.0007*`) | `0.4352` |
| `minus_sale_time` (58) | `0.4646` (`-0.0020*`) | `0.4418` (`-0.0002`) | `0.4426` (`-0.0002`) | — | — | `0.4350` |
| `only_location_coords` (2) | `0.6276` (`R² -0.055`) | `0.4800` (`+0.0379*`) | `0.4830` (`+0.0402*`) | — | — | `0.4686` |
| `only_acs_tract_context` (29) | `0.5103` (`+0.0437*`) | `0.4842` (`+0.0421*`) | `0.4847` (`+0.0419*`) | — | — | `0.4794` |
| `only_pluto_physical_raw` (24) | `0.5009` (`+0.0343*`) | `0.4861` (`+0.0441*`) | `0.4857` (`+0.0429*`) | — | — | `0.4751` |

*\* 95% calendar-week block bootstrap CI excludes zero.*

### Key Scientific Takeaways

1. **Cross-Group Proxy Substitution vs. Linear/Tree Contrast:** Training Spearman correlations ([`group_proxy_correlations.csv`](group_proxy_correlations.csv)) confirm strong redundancy between `size_and_units` (`bldgarea`) and `engineered_ratios` (`building_area_per_floor`, `|r| = 0.7807`), `zoning` (`residfar`) and `acs_tract_context` (`tract_detached_housing_share`, `|r| = 0.7254`), and `location_coords` (`latitude`) and `acs_tract_context` (`tract_oil_heat_share`, `|r| = 0.6553`). Linear `ridge` fails catastrophically on raw coordinates (`only_location_coords` `R² = -0.055`) and relies heavily on ACS linear aggregates (`minus_acs_tract_context` `+0.0344` RMSLE). Conversely, tree ensembles extract high-resolution spatial surfaces directly from `(latitude, longitude)` (`only_location_coords` gets `0.4686` on `boost3`) and only collapse (`+0.0432–0.0443`) when **both** coordinates and ACS are removed (`minus_location_and_acs`).
2. **Temporal Drift in ACS vs. Stacking Gain:** On `minus_acs_tract_context` (`30` features), both `huber_log_stack_top5` (`0.430493` vs `0.431915`, `R² = 0.6991` vs `0.6809`, nested OOF `0.376686` vs `0.377767`) and `huber_log_stack_boost3` (`0.432830` vs `0.435427`, CI `[-0.004262, -0.001021]`) improve over the full 59-column feature set. Because `tract_median_gross_rent` shifts strongly between `2019` and `2022` (`PSI = 0.3354`, see Analysis E), ACS features help linear models cross-sectionally while adding vintage/drift variance to boosted tree ensembles that already observe `latitude`/`longitude`.
3. **Engineered Density Ratios Help `GBM` & Stacker:** Dropping the 3 engineered ratios worsens `gbm` (`+0.001050`, CI `[+0.000205, +0.001832]`), `huber_log_stack_top5` (`+0.000663`, CI `[+0.000117, +0.001230]`, nested OOF `0.377929` vs `0.377767`), and `ridge` (`+0.000459`), justifying their inclusion while noting single histogram learners (`lightgbm`, `catboost`) absorb raw numerator/denominator interactions (`-0.0002`).

## 3. Train-Only Mutual Information Selection & Re-Tuning (`k = 3..59`)

- **Strict Fold Isolation:** MI regression on `log1p(sale_price)` was computed solely on training rows (`sample_cap = 24,000`, `seed = 42`) per fold. Top-10 `2019–2021` ranked features: `longitude`, `bldgarea`, `zonedist1`, `tract_housing_density`, `latitude`, `bldgclass`, `building_area_per_floor`, `residfar`, `tract_detached_housing_share`, `tract_three_plus_vehicle_share`.
- **Selection Curves ([`feature_selection.csv`](../feature_selection.csv)):** Just `k = 10` MI features capture `~98%` of tree RMSLE performance (`lightgbm` `0.4492`, `forest` `0.4449`, `gbm` `0.4397`). Pruning the bottom 9 lowest-MI covariates at `k = 50` matches or marginally beats `k = 59` across `lightgbm` (`0.4416` vs `0.4421`, OOF `0.3981` vs `0.3979`), `catboost` (`0.4420` vs `0.4428`), `xgboost` (`0.4419` vs `0.4420`), `ridge` (`0.4645` vs `0.4666`), and `gbm` (`0.435386` vs `0.435374`, `R² 0.6544` vs `0.6406`).
- **Compact `k = 35` Re-Tuning Verification ([`mi_retune_trials.csv`](mi_retune_trials.csv)):** 5-trial `ParameterSampler` search at `k = 35` confirmed Phase 07's `lightgbm` recipe (trial 3, `[7, 48]`, `0.39954` OOF / `0.44364` 2022) remained optimal, while `ridge` slightly preferred lower regularization (`alpha = 1.588` vs `17.068`, `0.42602` vs `0.42613` OOF, `0.46780` vs `0.46763` 2022). Thus, full-set hyperparameter selection did not disadvantage compact tree subsets.
