# CasaCast — Real Estate Price Prediction (Ames Housing)

CasaCast predicts residential sale prices in Ames, Iowa from 79 property attributes. We benchmark PCA, a Decision Tree, a Random Forest and five boosting algorithms. We then analyse the models through feature ablation, visualisation, efficiency and interpretability, and serve everything through **CasaCast**: a web app with a FastAPI backend and a custom HTML/JS frontend.

See **[PLAN.md](PLAN.md)** for the dataset decision, the pipeline flowchart and the rubric coverage matrix.

## Results (585 held-out houses)

| Model | CV RMSLE | Test RMSE | MAE | MAPE | R² | Train time | Size |
|---|---|---|---|---|---|---|---|
| **CatBoost** | 0.113 | **$17,986** | $11,248 | 6.9% | **0.949** | 3.8 s | 285 KB |
| Gradient Boosting | 0.115 | $18,245 | $11,664 | 7.1% | 0.948 | 1.0 s | 874 KB |
| Ridge (baseline) | 0.116 | $18,256 | $12,543 | 7.6% | 0.947 | 0.06 s | 8 KB |
| LightGBM | 0.115 | $18,689 | $11,897 | 7.2% | 0.945 | 0.4 s | 276 KB |
| XGBoost | 0.114 | $18,738 | $12,044 | 7.2% | 0.945 | 1.1 s | 679 KB |
| PCA + Ridge | 0.119 | $18,899 | $12,949 | 7.8% | 0.944 | 0.08 s | 193 KB |
| Random Forest | 0.129 | $20,158 | $13,066 | 7.8% | 0.936 | 3.1 s | 23 MB |
| AdaBoost | 0.133 | $21,398 | $14,920 | 8.9% | 0.928 | 6.7 s | 1.5 MB |
| Decision Tree | 0.167 | $29,965 | $19,882 | 11.9% | 0.858 | 0.07 s | 13 KB |

Full numbers are in `reports/benchmark.csv`. Re-running `src.train` regenerates them, and timings vary by machine.

**Key findings**
- Gradient-boosted trees win, but a well-regularised **Ridge on a log target with engineered features comes within 1.5%** while training 60× faster. On this data, careful feature engineering matters about as much as the choice of algorithm.
- **Bagging vs boosting:** the Random Forest reduces variance but can't fix bias. Boosting corrects residuals step by step and beats it by about 10% RMSE, while also being smaller.
- **Ablation (A):** removing the *Size* group raises error by about 23%, *Quality* by about 6%. Size alone gives R² 0.89. On the training set, 61 of 224 principal components capture 95% of the variance. The PCA sweep raises RMSE for the tree ensembles and changes Ridge only slightly. The single Decision Tree improves from $29,965 to $25,906 at 30 components.
- **Visualisation (B):** PC1 correlates r = 0.93 with log price. Errors are largest for *Budget* houses (about 13% MAPE) and in IDOTRR, Edwards and OldTown. Residuals are highly correlated across models (r ≈ 0.84), so the hard houses are hard for every model, and many are abnormal or family sales.
- **Efficiency (C):** the Pareto-efficient models are Ridge, Gradient Boosting and CatBoost. The Random Forest is the largest model (23 MB) and is not on the front.
- **Interpretability (F):** `QualxArea`, `TotalSF`, `OverallQual` and house age dominate in SHAP and permutation importance. Partial dependence shows that going from quality 1 to 10 more than doubles the predicted price.

## Project structure

```
data/raw/AmesHousing.csv        full De Cock release (2,930 × 82)
src/
  config.py                     paths, seed, CV settings
  data.py                       cleaning, feature engineering, leakage-safe preprocessor, split
  eda.py                        EDA figures + summary
  models.py                     model zoo + hyperparameter search spaces
  train.py                      tuning, benchmark, efficiency (Analysis C), saves models
  analysis_ablation.py          Analysis A
  analysis_viz.py               Analysis B
  analysis_interpret.py         Analysis F
  artifacts.py, metrics.py, plotting.py   shared helpers
  inference.py                  shared prediction / SHAP / what-if service used by the UIs
webapp/
  server.py                     FastAPI backend (REST API + serves the frontend)
  static/                       CasaCast frontend (index.html, styles.css, app.js)
app/streamlit_app.py            secondary analyst dashboard (Streamlit)
models/                         fitted pipelines (*.joblib) + metadata.json
reports/                        CSVs, markdown summaries, figures/
```

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # macOS: `brew install libomp` first (XGBoost/LightGBM)
python -m src.eda                          # ~10 s
python -m src.train                        # ~4 min (tunes 9 models)
python -m src.analysis_ablation            # ~1.5 min
python -m src.analysis_viz                 # ~20 s
python -m src.analysis_interpret           # ~3 min
uvicorn webapp.server:app --port 8000     # CasaCast web app → http://localhost:8000
streamlit run app/streamlit_app.py         # optional analyst dashboard → http://localhost:8501
```

On Windows PowerShell, create the environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` before installing the requirements. Run `python -m unittest discover -s tests -v` to check held-out predictions and inference edge cases.

The trained models are committed in `models/`, so you can skip the training steps and start the web app straight away.

## UI features: CasaCast web app

| Page | What it does |
|---|---|
| **Estimate** | Describe a house (about 25 attributes with friendly controls, plus starter/family/luxury presets) and get a live price from any of the 9 models. Also shows an 80% likely range from test-set errors, price per sq ft, all-model consensus, a **per-house SHAP "what's driving this price"** breakdown, every model's opinion, and comparable homes that really sold |
| **What-if** | Should you renovate or add a garage? Sweep one attribute and compare each model's price curve, with the change in dollars per step |
| **Market** | Neighbourhood price ranking (coloured by $/sq ft), interactive area-vs-price scatter with a neighbourhood filter, and yearly price trend |
| **Models** | Sortable benchmark table with best values highlighted, metric toggle chart, accuracy-vs-cost bubble chart, and a plain-English guide to each algorithm |
| **Insights** | All EDA, A, B, C and F figures with written findings, plus a click-to-zoom lightbox |
| **Batch** | Drag and drop a CSV (original or tidy column names), choose models, preview the results, see accuracy if `SalePrice` is included, and download predictions |

**Architecture:** browser → `fetch` → FastAPI (`webapp/server.py`) → `src/inference.py` → the saved sklearn pipelines in `models/`. The same pipelines and feature engineering are used in training, so predictions in the UI exactly match the benchmark. Plotly.js is served locally, so the app works offline during a demo.

## Limitations (for the viva)
- Data covers 2006–2010 in a single city, so absolute prices don't transfer to other markets or years without retraining.
- The test set (585 houses) is small, so differences of a few hundred dollars between the top 5 models are within noise. Use the CV standard deviation.
- `SaleCondition` is only known at sale time. Abnormal and family sales are inherently hard to predict.
- When the UI fills untouched fields with typical values, predictions are less accurate than with a full record (MAPE roughly doubles when only 7 fields are given).
- Tree models can't extrapolate beyond the range of the training data, for example very large or very new houses.

Dataset: De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.* Journal of Statistics Education 19(3).

## Project handoff

The NYC research track is currently at Phase 02B. Start with the [AI and contributor handoff](docs/AI_HANDOFF.md) for the current evidence, reproduction commands and remaining gates.

## Phase 03 release

The cleaned NYC data gate passed with 106,270 unique transactions and 59 useful predictors. See the [Phase 03 report](reports/phases/phase_03.md) for reconciliation, local reproduction and holdout safeguards. NYC replaces Ames as the primary coursework modelling dataset because the official property and Census sources provide sufficient records, verified predictors and point-in-time coverage. Ames remains the legacy application.
