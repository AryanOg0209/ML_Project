# Phase 11 prediction intervals

The predictor lock was written before the authorized 2023 target read. It fixes `geometry_acs_reduced_no_lightgbm` for full inputs and `limited_gbm` for limited inputs. The point models use 73,299 strict pre-calibration development rows, excluding property groups in protected periods. Frozen 2024 final-test targets remained sealed. [Predictor lock](selection_lock.json) · [Calibration binding](phase11/calibration_binding.json)

## Development selection

The fixed comparison reused the approved Phase 07 recipes and rolling 2021 windows with train-only preprocessing and nested stacking. The chronological OOF metric pools folds 2–5. Near-ties within 0.001 RMSLE favor fewer base estimators. The 2022 column reports context from the prior selection year. It plays no part in the ranking. The published comparable-sales benchmark is aligned to the same fold sizes and copied from its checksum-verified Phase 06 report. [Phase 11 comparison](phase11/candidate_comparison.csv) · [Published comparable benchmark](phase06/fold_metrics.csv)

| Candidate | Nested chronological RMSLE | 2022 contextual RMSLE |
|---|---:|---:|
| geometry_acs_reduced_no_lightgbm | 0.376431 | 0.430296 |
| acs_reduced_no_lightgbm | 0.376634 | 0.430507 |
| acs_reduced_top5 | 0.376682 | 0.430493 |
| recency_geometry_acs_reduced_no_lightgbm | 0.376742 | 0.430844 |
| top5 | 0.377767 | 0.431915 |
| boost4 | 0.378948 | 0.433961 |
| gbm | 0.381265 | 0.435374 |
| published_comparables | 0.417288 | 0.462150 |

The candidates isolate ACS removal, LightGBM removal within the ACS-reduced design, masking inconsistent lot dimensions, and then a fixed 365-day exponential half-life. They do not retune base hyperparameters. The shortlist uses knowledge from earlier phases and the nested results still reflect prior use of the 2021 tuning folds. Limited-mode selection compares the masked full predictor and a dedicated GBM on the same development rows. The frozen limited input form keeps verified location and basic property characteristics. [Limited input study](limited_input_study.csv) · [Inference contract](../docs/INFERENCE_CONTRACT.md)

The selected geometry-screened stack retains GBM, XGBoost, random forest and CatBoost. The recency variant lowered 2022 MAE and reduced 2022 luxury underprediction, but its nested RMSLE was higher and the frozen ranking gave priority to the earlier folds. The selected model's 2022 luxury median bias was about −$699,000. Its small overall RMSLE gain therefore does not resolve luxury valuation. The locked model uses a subset of the 59 eligible candidate fields in the Phase 03 dataset.

## Calibration design and later coverage

The interval targets 80% marginal coverage. For each mode, the global method takes the ceil((n+1) × 0.8) order statistic of absolute log1p residuals. Adaptive scales by 0.12 plus log-scale ensemble disagreement. Borough intervals use separate absolute-residual quantiles when at least 300 samples are available and fall back to the global quantile otherwise. Signed residual quantiles are an empirical asymmetric comparison. The inversion uses expm1 with a zero lower bound. No point correction was fitted.

The serving procedures were chosen on forward development simulations. Full mode uses **global** and limited mode uses **global**. The following 2023 forward check fits interval parameters to 13,016 January–September observations and measures performance on 4,361 October–December observations. Serving parameters are then computed using all 17,377 eligible 2023 observations with the same frozen procedures. The Q4 results estimate forward behavior for the earlier January–September fit. [Development simulations](phase11/development_interval_simulation.csv) · [Coverage and widths](phase11/calibration_diagnostics.csv)

The limited GBM has no ensemble dispersion. Its adaptive approximation therefore reduces to the global method up to numerical precision.

| Mode | Method | Q4 rows | Coverage | Median width | Mean width |
|---|---|---:|---:|---:|---:|
| full | global | 4,361 | 80.85% | $526,203 | $636,026 |
| full | adaptive | 4,361 | 80.46% | $500,347 | $656,543 |
| full | borough | 4,361 | 80.69% | $515,477 | $645,967 |
| full | signed_empirical | 4,361 | 80.17% | $489,739 | $591,952 |
| limited | global | 4,361 | 80.49% | $506,703 | $602,817 |
| limited | adaptive | 4,361 | 80.49% | $506,703 | $602,817 |
| limited | borough | 4,361 | 79.52% | $494,578 | $624,874 |
| limited | signed_empirical | 4,361 | 79.59% | $502,005 | $597,228 |

### Full-mode serving procedure across Q4 groups

| Slice | Segment | Rows | Coverage | Below range | Above range | Median point bias |
|---|---|---:|---:|---:|---:|---:|
| borough | bronx | 477 | 81.13% | 15.51% | 3.35% | $-3,188 |
| borough | brooklyn | 1,201 | 73.44% | 16.90% | 9.66% | $27,811 |
| borough | manhattan | 40 | 55.00% | 37.50% | 7.50% | $877,825 |
| borough | queens | 1,755 | 83.19% | 12.19% | 4.62% | $11,726 |
| borough | staten_island | 888 | 87.27% | 9.46% | 3.27% | $-7,635 |
| actual_price_diagnostic_only | low_25k_or_less | 9 | 0.00% | 100.00% | 0.00% | $706,849 |
| actual_price_diagnostic_only | other | 4,147 | 82.47% | 13.70% | 3.83% | $9,671 |
| actual_price_diagnostic_only | luxury_over_2m | 205 | 51.71% | 6.34% | 41.95% | $-597,153 |
| ood | unwarned | 4,160 | 81.85% | 13.08% | 5.07% | $6,250 |
| ood | warned | 201 | 60.20% | 22.89% | 16.92% | $28,074 |

Property type and quarter are available in the CSV. Price-band slices use actual prices for evaluation only. Geographic, low-price, and luxury slices can be substantially less reliable than the overall result. A few sales can dominate a small group's estimated coverage. The model is limited to supported NYC parcels. Exchangeability can fail under temporal and geographic shift, so there is no guaranteed chronological or individual coverage. 2024 empirical coverage remains unevaluated.
