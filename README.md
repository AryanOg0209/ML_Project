# CasaCast NYC: Real Estate Price Prediction

CasaCast predicts the sale price of residential properties in New York City and flags sales whose price diverges sharply from the model value (possibly over- or under-valued). It is a **hedonic valuation model at the moment of sale**, trained on **485,151 real transactions (2016–2025)** with **95 features from 6 official sources**. Every model is evaluated forward in time on sales it has never seen.

See **[PLAN.md](PLAN.md)** for the rubric coverage matrix, the pipeline flowchart and the team split.

## Dataset

| Source | Publisher | What it adds |
|---|---|---|
| **Rolling Sales** (citywide, 2016–2025) | NYC Department of Finance | transactions: price (target), date, class, units, areas, year built, coordinates |
| **PLUTO** | NYC Department of City Planning | lot and building: floor area, floors, units, zoning, FAR, historic district |
| **ACS 2017–21 5-year** (census tracts) | US Census Bureau | income, home value, rent, education, poverty, vacancy, tenure, commute |
| **Subway stations** | MTA | distance to nearest station, stations within 800 m |
| **Complaint data** | NYPD | previous calendar year's complaints in the precinct |
| **FRED** | St. Louis Fed (Freddie Mac, BLS, S&P) | mortgage rate, CPI, unemployment, Case-Shiller NY, fed funds (all publication-lagged) |

- **Scope:** single-property residential sales: 1–3 family houses (222k), condo units (133k), co-op units (130k), across all 5 boroughs.
- **Cleaning** (`reports/cleaning_log.csv`): non-market transfers under $10k, bulk and portfolio deeds (one price over many units), same-day duplicates, sales under 15% of the neighbourhood's prior level, and whole-building deeds filed as apartments. Implausible areas and years are set to missing, not deleted, and **the luxury tail is never trimmed**.
- **Validation:** all 20 checks against the brief pass (`reports/dataset_validation.md`): ≥100k rows, 50+ features, coverage across years, boroughs and types, join rates ≥98.5%, no duplicates, and no single-feature leak.
- **Leakage audit:** in `src/features.py` (`LEAKAGE_AUDIT`) and on the web app's *Data* page. Assessed values and "final roll" classes are excluded. Past-sales features (neighbourhood, zip and building price levels, previous sale) use **only training-period sales from strictly earlier dates**, and are frozen after the cutoff.

## Prediction setting

- **Target:** `log(sale price)`. Raw prices have skew 18, logs 0.5. Errors become relative. Metrics are reported in both log and dollar terms.
- **Split by date:** train **2016–2022** (357k) → tune on **2023** (41k) → test once on **2024–2025** (87k). A random split would leak future market conditions.
- **Baselines** (as the brief requires): global median, neighbourhood × type median, and OLS on 5 core features.

## Results (86,531 test sales, 2024–25)

| Model | Family | Val RMSLE | **Test RMSLE** | **R² (log)** | MdAPE | within ±10% | MAE | Train | Size |
|---|---|---|---|---|---|---|---|---|---|
| **Ensemble (val-weighted)** | Ensemble | 0.338 | **0.357** | **0.793** | **18.1%** | 28% | $346k | 184 s | 17.1 MB |
| LightGBM | Boosting | 0.340 | 0.358 | 0.791 | 18.2% | 28% | $347k | 69 s | 8.3 MB |
| XGBoost | Boosting | 0.340 | 0.359 | 0.790 | 18.2% | 27% | $350k | 52 s | 6.3 MB |
| CatBoost | Boosting | 0.342 | 0.360 | 0.789 | 18.6% | 27% | $350k | 62 s | 2.5 MB |
| Gradient Boosting | Boosting | 0.347 | 0.365 | 0.783 | 18.6% | 27% | $356k | 715 s | 1.2 MB |
| Random Forest | Bagging | 0.355 | 0.373 | 0.773 | 18.9% | 27% | $367k | 123 s | 45.0 MB |
| Decision Tree | Tree | 0.385 | 0.404 | 0.734 | 20.5% | 25% | $407k | 24 s | 0.2 MB |
| Ridge | Linear | 0.390 | 0.412 | 0.724 | 21.8% | 23% | $416k | 9 s | <0.1 MB |
| AdaBoost | Boosting | 0.388 | 0.415 | 0.720 | 23.7% | 21% | $417k | 1307 s | 3.3 MB |
| PCA + Ridge | PCA | 0.400 | 0.418 | 0.716 | 20.5% | 27% | $420k | 8 s | 0.2 MB |
| Neighbourhood median | Baseline | 0.526 | 0.546 | 0.515 | 28.8% | 17% | $551k | – | – |
| OLS, 5 core features | Baseline | 0.588 | 0.607 | 0.400 | 33.7% | 15% | $599k | – | – |
| Median | Baseline | 0.802 | 0.811 | –0.07 | 42.4% | 13% | $727k | – | – |

MAE is in dollars and dominated by a few $10–250M sales. The median absolute % error (MdAPE) and the per-segment errors in `reports/benchmark_segments.csv` are the honest headline. Timings depend on the machine.

**Key findings**
- **Every learned model beats all three baselines.** The ensemble cuts the neighbourhood-median baseline's RMSLE by 35%.
- **Gradient-boosted trees win.** LightGBM, XGBoost and CatBoost are within 0.002 RMSLE of each other. The **validation-weighted ensemble** (non-negative weights learned on 2023 only: LightGBM 50%, XGBoost 26%, CatBoost 25%) is best, but its gain is small. The boosters' errors correlate at r ≈ 0.86, so averaging can't remove much.
- **New information beat model tweaking.** Adding the apartment floor (parsed from the unit number) and the same-building price level raised the ensemble's R² from 0.776 to 0.793, and Ridge's from 0.635 to 0.724.
- **Bagging vs boosting:** Random Forest reduces variance but not bias. Boosting fixes residuals step by step and wins. AdaBoost's reweighting chases outliers (distressed sales), so it ranks last among the boosters.
- **Errors by segment (ensemble):** houses 17.0%, condos 19.2%, co-ops 19.5% MdAPE. Apartments have no recorded unit size. Repeat sales 13.7% vs first-in-data 19.6%. 2024: 17.2% → 2025: 19.0%, so error grows with distance from training. The bottom and top 10% of prices are hardest (21.8% and 28.8%), with shrinkage towards the mean.

## Analyses (A, B, C, E, F, plus imputation)

| Analysis | Script | Headline |
|---|---|---|
| **A · Ablation & PCA** | `src/analysis_ablation.py` | drop-one-group across 7 models, single-group models, PCA with vs without for 4 families, top-k selection |
| **B · Visualisation** | `src/analysis_viz.py` | predicted vs actual (incl. high-value), bias by decile, monthly drift through 2024-25, residual map, PCA class separation |
| **C · Efficiency** | `src/train.py` | train time, latency, size, Pareto front: PCA+Ridge, Ridge, Decision Tree, XGBoost, LightGBM, Ensemble |
| **E · Error analysis** | `src/analysis_errors.py` | by borough, type, price segment, age, year, repeat sale; luxury vs distressed; cross-model error agreement |
| **F · Interpretability** | `src/analysis_interpret.py` | SHAP (5 tree models), group permutation importance (all 9 learned models), PDP + ICE, economic sanity check |
| Imputation comparison | `src/analysis_imputation.py` | median vs median+indicator vs group median vs KNN vs MICE: reconstruction and downstream accuracy |

Each writes a markdown summary to `reports/` and figures to `reports/figures/`. All of them are on the web app's *Insights* page.

## CasaCast web app

| Page | What it does |
|---|---|
| **Estimate** | Search an address or click the map to snap to a real NYC tax lot. Building, Census and market data load automatically. Set class, floor area (houses), floor (apartments), year built and valuation month. You get a price from any model or the ensemble, an **80% range** from that model's test errors, every model's opinion, a **SHAP breakdown** by feature and group, nearby comparable sales on a map, and an **"is this price fair?"** check against an asking or sold price |
| **Mispricing** | 2024-25 test sales that sold well above or below the model value, on a map and in a table, filterable by borough, type and gap size. This is the brief's core objective |
| **What-if** | Sweep valuation date (market cycle), floor area, year built, apartment floor or previous sale price, and compare models |
| **Market** | price map, quarterly trends and volumes with the split boundaries marked, neighbourhood ranking, borough × type |
| **Models** | sortable benchmark, metric charts, error by segment, accuracy vs cost, ensemble weights, model guide |
| **Insights** | every analysis summary and figure |
| **Data** | validation checklist, cleaning log, leakage audit, feature groups |
| **Batch** | upload a CSV with `bbl` (or borough/block/lot), including official DOF Rolling Sales exports. You get valuations, gaps and accuracy |

## Project structure

```
src/
  config.py                paths, seed, chronological split dates
  sources.py               downloads all raw sources (keyless public endpoints)
  build_dataset.py         cleaning, joins, time-aware features  -> data/processed/nyc_sales.parquet
  validate_dataset.py      20 checks against the brief           -> reports/dataset_validation.md
  features.py              feature groups, leakage audit, split, preprocessor
  models.py                baselines + model zoo + search spaces
  train.py                 tuning on 2023, benchmark on 2024-25, efficiency (C), ensemble
  metrics.py               log and dollar metrics, segment report
  eda.py                   EDA figures + summary
  analysis_*.py            imputation, A, B, E, F
  inference.py             valuation service used by the web app
webapp/server.py, static/  FastAPI backend + HTML/JS frontend
models/                    fitted pipelines + metadata.json
reports/                   CSVs, markdown summaries, figures/
```

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # macOS: brew install libomp (XGBoost/LightGBM)
python -m src.sources                      # download raw data (~600 MB, 5-10 min)
python -m src.build_dataset                # build the modelling table (~4 min)
python -m src.validate_dataset             # dataset checks
python -m src.eda
python -m src.train                        # ~2.5 h on 8 cores (AdaBoost/GBM are single-threaded)
                                           # REUSE_PARAMS=reports/metadata_run1.json skips re-tuning those two
python -m src.analysis_imputation          # ~40 min (KNN is slow by nature)
python -m src.analysis_ablation            # ~45 min
python -m src.analysis_viz && python -m src.analysis_errors && python -m src.analysis_interpret
uvicorn webapp.server:app --port 8000      # http://localhost:8000
```

On Windows PowerShell, create the environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Run `python -m unittest discover -s tests -v` to check the split, leakage guarantees, model reproducibility and API edge cases (8 tests).

The raw and processed data are not committed (about 900 MB). `src.sources` re-downloads them, and the trained models are in `models/`.

## Limitations

- **No unit floor area for apartments** in the registry, so co-op and condo predictions rely on building-level proxies and the parsed floor.
- PLUTO and the ACS are snapshots, not dated to each sale. Post-sale information is masked (renovations after the sale, rebuilt lots), and the ACS vintage was published before the test period.
- Condition, renovation, views and distress are not recorded, so the extremes shrink towards the mean. Large gaps are flags for review, not verdicts.
- The models learn correlation, not causation. For example, mortgage rates and the time trend are confounded in 2022-25.
