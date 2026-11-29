# CasaCast NYC: Plan, rubric coverage and team split

## 1. Problem statement
A property valuation firm needs reliable, defensible estimates of residential sale prices, plus a way to flag sales whose price diverges sharply from the model value. **Task:** regression on `log(sale price)`. **Setting:** a hedonic valuation model at the moment of sale. Every feature must be known on the sale date.

## 2. Dataset decision

| Candidate | Rows | Features | Verdict |
|---|---|---|---|
| **NYC DOF Rolling Sales + PLUTO + ACS + MTA + NYPD + FRED** | 485k cleaned | 95 | ✅ **Chosen.** Government registry, named in the brief, rich joins |
| HM Land Registry Price Paid (UK) + EPC | millions | ~15 + EPC | EPC bulk data needs registration. Good alternative |
| Ames Housing | 2,930 | 80 | ❌ The brief rejects it as a toy dataset |
| King County | 21,613 | 19 | ❌ Rejected by the brief, and too small |

## 3. Pipeline

```mermaid
flowchart TD
    S1[DOF Rolling Sales 2016-25<br/>846k rows] --> C[Cleaning<br/>residential classes, &lt;$10k, bulk/portfolio deeds,<br/>duplicates, relative-price outliers, building deeds]
    S2[PLUTO lots] --> J
    S3[ACS 2017-21 tracts] --> J
    S4[MTA subway] --> J
    S5[NYPD precinct crime] --> J
    S6[FRED macro, lagged] --> J
    C --> J[Joins<br/>BBL, same-block fallback, 2020 tract,<br/>BallTree distances, precinct-year, month]
    J --> F[Feature engineering<br/>age, ratios, calendar, apartment floor,<br/>time-aware price levels: nbhd / zip / building,<br/>previous sale: training period, strictly earlier]
    F --> V[Validation: 20 checks + leakage audit]
    V --> SP[Chronological split<br/>train 2016-22, val 2023, test 2024-25]
    SP --> P[sklearn Pipeline, fit on train only<br/>median impute + missing flags, scale, one-hot]
    P --> M{13 models}
    M --> M1[Baselines: median, nbhd median, OLS-5]
    M --> M2[Ridge, PCA + Ridge]
    M --> M3[Decision Tree, Random Forest]
    M --> M4[AdaBoost, GBM, XGBoost, LightGBM, CatBoost]
    M1 & M2 & M3 & M4 --> T[Tune on 2023 validation]
    T --> E[Ensemble: NNLS weights on 2023]
    E --> B[Test once on 2024-25<br/>log + dollar metrics, per segment]
    B --> A1[A ablation & PCA] & A2[B visualisation] & A3[C efficiency] & A4[E error analysis] & A5[F interpretability]
    B --> UI[CasaCast web app: estimate, mispricing screener,<br/>what-if, market, models, insights, data, batch]
```

## 4. Rubric coverage

| Rubric item | Marks | Where | Evidence |
|---|---|---|---|
| **EDA & preprocessing** | 2 | `eda.py`, `build_dataset.py`, `validate_dataset.py`, `analysis_imputation.py` | regions, types, time span, volume per period, price distribution, seasonality, geography (`eda_*`, `data_*`); skew, VIF, multicollinearity; missingness by type and year; **2+ imputation strategies compared**; faulty-record log; **leakage audit table**; chronological split |
| **PCA** | 1 | `models.py` (PCA + Ridge), `analysis_ablation.py` | explained-variance curve (fit on the training period), **with vs without PCA** for Ridge, DT, RF and LightGBM |
| **Decision Tree** | 1 | `models.py` | benchmark row + tree structure figure |
| **Random Forest** | 1 | `models.py` | benchmark row |
| **Boosting (all types)** | 2 | AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost | 5 benchmark rows |
| Baselines (brief §2) | – | median, neighbourhood × type median, OLS on 5 core features | 3 benchmark rows |
| Comparison | – | `train.py`, `metrics.py` | RMSLE, R², MAE, RMSE, MdAPE, within ±10/20%, top/bottom-decile errors, per period |
| **A. Ablation** | 2 | `analysis_ablation.py` | drop-group (7 models), single-group, PCA sweep, top-k |
| **B. Visualisation** | 2 | `analysis_viz.py`, `eda.py` | price maps, temporal trends, predicted vs actual incl. high-value, drift, residual map |
| **C. Efficiency** | 2 | `train.py` | train time, latency, size, complexity, Pareto front |
| **E. Error analysis** | 2 | `analysis_errors.py` | by region, type, price segment, year, age, luxury and distressed; model agreement |
| **F. Interpretability** | 2 | `analysis_interpret.py` | SHAP, permutation, PDP/ICE on floor area, age, distance to centre, economic sanity check |
| **UI** | 2 | `webapp/` | map-based valuation with error range, model comparison, SHAP, comparables map, **mispricing screener**, what-if, batch (DOF format), data audit |
| Viva | 5 | this file + README | each member owns one area but knows all of it |

We complete **five** of the six analyses (A, B, C, E, F) where three are required. That leaves margin if a grader is strict on any of them.

## 5. Key design decisions (viva talking points)
1. **Log target:** price skew 18 → 0.5. Errors become relative, so a $100k miss on a $300k home counts more than on a $5M one.
2. **Chronological split, not random:** markets move. Training to 2022 and testing on 2024-25 is the honest forward test, and performance drift is reported per year.
3. **Time-aware target features:** neighbourhood, zip and building price levels and the previous sale use only training-period sales from strictly earlier dates. They are frozen at the cutoff, so test labels never leak into features (verified by a check).
4. **Two kinds of missingness:** structural gaps (no apartment floor area in the registry, no earlier sale) get a missing flag. Incidental gaps get the median. Compared against group median, KNN and MICE: KNN fills most accurately, but median + flag predicts as well at a fraction of the cost.
5. **PLUTO is a 2025 snapshot:** alteration years after the sale are zeroed, and building fields are blanked if the lot was rebuilt after the sale.
6. **Macro data is lagged** by its publication delay: mortgage 1 month, CPI and unemployment 2, Case-Shiller 3.
7. **Ensemble weights are learned on 2023 validation only**, so they're never tuned on test.
8. **Cleaning never trims the luxury tail.** Only non-market transfers, bulk deeds and building deeds filed as units are removed.

## 6. Team split (4–5 members)

| Member | Owns | Must also be able to explain |
|---|---|---|
| 1 | Data sources, cleaning, joins, validation (`sources.py`, `build_dataset.py`, `validate_dataset.py`) | leakage audit, why a chronological split, time-aware features |
| 2 | EDA + imputation (`eda.py`, `analysis_imputation.py`) | log target, VIF, missingness patterns, why median + flag |
| 3 | Models, tuning, benchmark, ensemble, efficiency (`models.py`, `train.py`) | how each algorithm works, bagging vs boosting, NNLS ensemble, metrics |
| 4 | Analyses A, B, E (`analysis_ablation.py`, `analysis_viz.py`, `analysis_errors.py`) | PCA maths, why PCA hurts trees, shrinkage at the extremes |
| 5 | Analysis F + UI (`analysis_interpret.py`, `inference.py`, `webapp/`) | SHAP values, how the UI rebuilds the 95-feature row from a tax lot |
