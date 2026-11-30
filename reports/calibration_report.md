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

## Targeted Phase 11 verification

Both modes reproduced the locked forecasts, saved signed residuals, OOD flags, fitted serving parameters, all published Q4 interval diagnostics and Q4 discrepancy aggregates. The original forward check fitted thresholds on 13,016 sales through September 30 and evaluated 4,361 sales beginning October 1. It had zero overlapping transaction IDs and 236 overlapping property groups. Purging every Q4 property from the fitting block left 12,770 sales and zero shared properties. Overall Q4 coverage after purging was 80.35% in full mode and 79.96% in limited mode. [Split and reproduction evidence](phase11/forward_check_audit.json)

The forward check evaluates earlier-fit thresholds on disjoint later transactions. This is a within-2023 prospective diagnostic. The full-year serving parameters also used Q4 labels, so Q4 provides no independent assessment of those parameters. The 2024 final holdout remains sealed.

| Mode | Actual price group | Covered / total | Coverage | Wilson 95% interval | Below / above bound | Median width |
|---|---|---:|---:|---:|---:|---:|
| full | above_2m | 106/205 | 51.7% | 44.9%–58.5% | 13 / 86 | $1,428,543 |
| full | at_or_below_25k | 0/9 | 0.0% | 0.0%–29.9% | 9 / 0 | $444,978 |
| limited | above_2m | 87/205 | 42.4% | 35.9%–49.3% | 6 / 112 | $1,355,795 |
| limited | at_or_below_25k | 0/9 | 0.0% | 0.0%–29.9% | 9 / 0 | $433,075 |

Wilson intervals describe binomial sampling variation under independence. Repeated properties and market dependence can make them too narrow. Full-mode luxury misses were predominantly above the upper bound, consistent with a median point underprediction of about $597,000. Limited-mode luxury median underprediction was about $797,000. The full predictor assigned 25 of 205 luxury sales estimates below the $1.5 million observable proxy for a higher-priced property. The lower endpoint exceeded all nine extreme low amounts in both modes. Dated comparables were available for all nine and the median observed amount was 2.1% of the comparable median. This supports a price discrepancy review. Transaction terms and distress status remain unverified. [Tail context](phase11/tail_context_review.json)

### Fixed alternatives

The two previously development-screened alternatives use model disagreement or borough. A fixed $1.5 million point-estimate tier is an additional sensitivity motivated by the earlier development tail findings. It fits an absolute log-residual threshold on the observable high-estimate group when it has at least 300 fitting rows and otherwise uses the global threshold. The common fit used 8,063 January–June rows after removing properties appearing in either evaluation block. The full and limited modes had 958 and 703 observations in that tier, respectively. Each procedure was assessed on 4,654 later Q3 sales without adjusting it on their outcomes. Q4 is a replayed exploratory comparison because its prior results were already known.

| Mode | Evaluation block | Method | Luxury covered / total | Luxury coverage | Luxury median width |
|---|---|---|---:|---:|---:|
| full | Q3 | global | 170/290 | 58.6% | $1,343,812 |
| full | Q3 | disagreement_adaptive | 187/290 | 64.5% | $1,779,886 |
| full | Q3 | borough | 188/290 | 64.8% | $1,632,474 |
| full | Q3 | predicted_luxury_tier | 218/290 | 75.2% | $2,098,749 |
| full | Q4 exploratory | global | 105/205 | 51.2% | $1,377,740 |
| full | Q4 exploratory | disagreement_adaptive | 119/205 | 58.0% | $1,700,537 |
| full | Q4 exploratory | borough | 122/205 | 59.5% | $1,671,537 |
| full | Q4 exploratory | predicted_luxury_tier | 140/205 | 68.3% | $2,151,737 |
| limited | Q3 | global | 114/290 | 39.3% | $1,226,154 |
| limited | Q3 | disagreement_adaptive | 114/290 | 39.3% | $1,226,154 |
| limited | Q3 | borough | 151/290 | 52.1% | $1,562,355 |
| limited | Q3 | predicted_luxury_tier | 199/290 | 68.6% | $2,211,443 |
| limited | Q4 exploratory | global | 84/205 | 41.0% | $1,309,738 |
| limited | Q4 exploratory | disagreement_adaptive | 84/205 | 41.0% | $1,309,738 |
| limited | Q4 exploratory | borough | 106/205 | 51.7% | $1,643,386 |
| limited | Q4 exploratory | predicted_luxury_tier | 121/205 | 59.0% | $2,362,192 |

No method established reliable 80% conditional coverage for either tail. The detailed CSV includes uncertainty, width, tail direction, boroughs and the low-price results for each alternative. The deployed intervals retain their original parameters, and the serving layer now gives explicit support warnings in both modes. [Full diagnostic table](phase11/tail_coverage_review.csv) · [Serving contract](../docs/INFERENCE_CONTRACT.md)
