# Real Estate Price Prediction — Implementation Plan

## 1. Dataset decision

| Candidate | Rows | Features | Missing values | Verdict |
|---|---|---|---|---|
| **Ames Housing (De Cock, 2011)** | 2,930 individual sales | 80 (23 nominal, 23 ordinal, 14 discrete, 20 continuous) | Yes, many, and they mean different things | ✅ **Chosen** |
| King County (Seattle) House Sales | 21,613 | 19 | None | Good backup. Too clean for the EDA marks, mostly driven by location |
| California Housing (sklearn) | 20,640 census blocks | 8 | None | Too few features, block averages rather than real houses |
| Kaggle "House Prices" | 1,460 | 79 | Yes | A subset of Ames, so we use the full version instead |

**Why Ames:** it is a peer-reviewed, widely benchmarked dataset (Journal of Statistics Education, 2011). It has real-world messiness: missing values where `NA` means "no garage" and others where it means "unknown", ordinal quality scales, and outliers the author documented. That gives every rubric item something to work with. File: `data/raw/AmesHousing.csv` (full 2,930-row release).

**Problem:** supervised **regression**. Predict `SalePrice` (USD) from the property's attributes. We model `log(SalePrice)` because prices are right-skewed, then report metrics back in dollars.

## 2. Pipeline flowchart

```mermaid
flowchart TD
    A[Raw Ames CSV<br/>2,930 × 82] --> B[EDA<br/>distributions, correlations,<br/>missingness, outliers]
    B --> C[Cleaning<br/>drop IDs, remove 5 documented outliers,<br/>NA→'None' where it means absent,<br/>0 for absent areas]
    C --> D[Feature engineering<br/>ordinal quality maps, TotalSF, HouseAge,<br/>TotalBath, PorchSF, flags]
    D --> E[Stratified 80/20 split<br/>by price quintile, seed 42]
    E --> F[sklearn ColumnTransformer<br/>fit on TRAIN only:<br/>median impute + scale, one-hot]
    F --> G{Model zoo}
    G --> G1[Linear / Ridge baseline]
    G --> G2[PCA → Ridge]
    G --> G3[Decision Tree]
    G --> G4[Random Forest]
    G --> G5[Boosting: AdaBoost, GBM,<br/>XGBoost, LightGBM, CatBoost]
    G1 & G2 & G3 & G4 & G5 --> H[Tuning: RandomizedSearchCV<br/>5-fold CV on train]
    H --> I[Benchmark on held-out test<br/>RMSE, MAE, R², MAPE, RMSLE]
    I --> J1[A · Feature ablation<br/>& PCA/selection curves]
    I --> J2[B · Data & prediction<br/>visualisation]
    I --> J3[C · Efficiency<br/>train/infer time, size]
    I --> J4[F · Interpretability<br/>SHAP, permutation, PDP]
    I --> K[Saved models + metadata<br/>models/*.joblib]
    J1 & J2 & J3 & J4 --> L[reports/ figures + CSVs]
    K & L --> M[CasaCast web app<br/>FastAPI + HTML/JS: predict, explain,<br/>what-if, market, batch CSV]
```

## 3. Rubric coverage matrix

| Rubric item | Marks | Where it's done | Deliverable |
|---|---|---|---|
| EDA & preprocessing | 2 | `src/eda.py`, `src/data.py` | `reports/figures/eda_*.png`, `reports/eda_summary.md` |
| PCA | 1 | `src/models.py` (PCA→Ridge), `src/analysis_ablation.py` (scree + component sweep) | benchmark row + `pca_*.png` |
| Random Forest | 1 | `src/models.py` | benchmark row |
| Boosting (all types) | 2 | AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost | 5 benchmark rows |
| Decision Tree | 1 | `src/models.py` | benchmark row + tree plot |
| Comparison | – | `src/train.py` | `reports/benchmark.csv`, comparison charts |
| **A. Feature ablation** | 2 | `src/analysis_ablation.py` | feature-group drop, top-k selection, PCA sweep, applied to every model |
| **B. Visualisation** | 2 | `src/eda.py`, `src/analysis_viz.py` | distributions, PCA 2-D class separation, predicted vs actual, residuals |
| **C. Efficiency** | 2 | `src/train.py` timings | train time, per-row latency, model size, performance-vs-cost plot |
| **F. Interpretability** | 2 | `src/analysis_interpret.py` | SHAP summary per model, permutation importance across models, PDP/ICE |
| UI | 2 | **CasaCast**: `webapp/` (FastAPI + custom frontend), plus `app/streamlit_app.py` | live prediction, per-house SHAP explanation, comparables, what-if curves, market explorer, benchmark dashboard, batch CSV |
| Viva | 5 | `README.md` + this plan | each member owns one area (below) but knows all of it |

We do **four** of the six analyses (A, B, C, F), one more than required, so there's a margin if a grader is strict on any of them.

## 4. Key design decisions (viva talking points)

1. **Log target.** `SalePrice` has skew ≈ 1.7. Taking the log makes errors relative (a $20k miss on a $100k house counts more than on a $500k house) and helps the linear models.
2. **No leakage.** All fitted preprocessing (imputers, scalers, encoders, PCA) lives inside an sklearn `Pipeline`, so it's fit on training folds only. Row-wise mappings (quality scales, engineered sums) need no fitting.
3. **Two kinds of NA.** For `Pool QC`, `Alley`, `Garage *` and `Bsmt *`, NA means "the house doesn't have one", so it becomes `'None'` or 0. For `Lot Frontage`, NA means genuinely unknown, so it's imputed with the training median.
4. **Outliers.** De Cock recommends removing houses with more than 4,000 sq ft of living area (5 rows, mostly unusual partial sales).
5. **Stratified split** on price quintiles, so test prices are distributed like train prices.
6. **Same features for every model**, so the comparison is fair.

## 5. Team split (4 members)

| Member | Owns | Must also be able to explain |
|---|---|---|
| 1 | EDA, cleaning, feature engineering (`data.py`, `eda.py`) | why log target, NA handling |
| 2 | Models + tuning + benchmark (`models.py`, `train.py`) | how each algorithm works, bagging vs boosting |
| 3 | Analyses A + C (ablation, efficiency) | PCA maths, cost/accuracy trade-off |
| 4 | Analyses B + F + UI (viz, SHAP, Streamlit) | SHAP values, how the UI calls the pipeline |

## 6. Run order

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # macOS: brew install libomp (for XGBoost/LightGBM)
python -m src.eda                        # EDA figures + summary
python -m src.train                      # tune, benchmark, efficiency, save models
python -m src.analysis_ablation          # Analysis A
python -m src.analysis_viz               # Analysis B
python -m src.analysis_interpret         # Analysis F
uvicorn webapp.server:app --port 8000    # CasaCast UI → http://localhost:8000
```
