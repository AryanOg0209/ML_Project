# CasaCast: Comprehensive Project Onboarding & Technical Reference Guide

## Current NYC application

Phase 13 is the current application checkpoint. From the repository root with verified serving artifacts available, run `python -m src.cli serve` for FastAPI or `python -m streamlit run app/streamlit_app.py` for the secondary analyst interface. Both serve historical 2023–2024 NYC valuations. Follow the current API contract for setup, valid fields, CSV import, safeguards and verification. The original Ames technical guide below is retained as project history. [Web API](docs/API_CONTRACT.md) · [Project handoff](docs/AI_HANDOFF.md) · [UI verification](reports/ui_test_report.md)

Welcome to **CasaCast**! This document is designed as an all-in-one onboarding masterclass for anyone joining this project. Whether you are reviewing the machine learning engineering, understanding the statistical choices, or preparing to present and defend the project in a viva/technical interview, this document covers **every file, mathematical equation, design decision, and empirical result** without unnecessary fluff.

---

## Table of Contents
1. [Project Overview & Business Problem](#1-project-overview--business-problem)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [File-by-File Repository Walkthrough](#3-file-by-file-repository-walkthrough)
4. [Data Engineering & Preprocessing Deep Dive](#4-data-engineering--preprocessing-deep-dive)
5. [Mathematical Foundations & Theoretical Principles](#5-mathematical-foundations--theoretical-principles)
6. [Machine Learning Models & Algorithms Under the Hood](#6-machine-learning-models--algorithms-under-the-hood)
7. [Empirical Benchmark & Leaderboard Analysis](#7-empirical-benchmark--leaderboard-analysis)
8. [The Four Deep In-House Analyses (Rubric Coverage)](#8-the-four-deep-in-house-analyses-rubric-coverage)
   - [Analysis A: Feature Ablation & Dimensionality](#analysis-a-feature-ablation--dimensionality)
   - [Analysis B: Data & Prediction Visualization](#analysis-b-data--prediction-visualization)
   - [Analysis C: Computational Efficiency & Pareto Frontier](#analysis-c-comput computational-efficiency--pareto-frontier)
   - [Analysis F: Interpretability & Explainability (SHAP & PDP)](#analysis-f-interpretability--explainability-shap--pdp)
9. [Deployment & User Interfaces](#9-deployment--user-interfaces)
10. [Viva & Technical Interview Guide](#10-viva--technical-interview-guide)

---

## 1. Project Overview & Business Problem

### What is CasaCast?
**CasaCast** is an end-to-end machine learning system that predicts residential real estate sale prices in **Ames, Iowa**. It takes up to 80 physical and transactional property attributes (such as square footage, construction quality, neighborhood, and remodel year) and outputs an accurate, calibrated market price estimate in US Dollars ($).

### The Dataset
The project utilizes the peer-reviewed **Ames Housing Dataset** compiled by Professor Dean De Cock (published in the *Journal of Statistics Education*, 2011).
- **Rows**: 2,930 property transactions between 2006 and 2010.
- **Features**: 80 raw features (23 nominal, 23 ordinal, 14 discrete, 20 continuous) + 2 ID columns + `SalePrice` target.
- **Why Ames over alternatives?**
  - *Boston Housing* is legacy, has ethical/racial variables, and only 506 rows.
  - *California Housing* contains census block aggregates rather than individual homes.
  - *King County* is clean and mostly dominated by geographic latitude/longitude.
  - *Ames Housing* offers real-world data science challenges: genuine missingness vs. feature absence, non-linear quality scales, heteroscedasticity, documented anomalies, and rich tabular complexity.

### Core Problem Formulation
Mathematically, this is a **supervised regression task**:
$$\hat{y} = f(\mathbf{x})$$
where $\mathbf{x} \in \mathbb{R}^d$ represents property characteristics, and $y = \text{SalePrice} \in \mathbb{R}^+$. Because real estate prices follow a right-skewed log-normal distribution, we formulate the optimization problem on the log scale:
$$z = \ln(1 + \text{SalePrice}) = \text{log1p}(\text{SalePrice})$$
Models predict $\hat{z}$, and predictions are converted back into currency for human evaluation via the inverse operation:
$$\widehat{\text{SalePrice}} = \exp(\hat{z}) - 1 = \text{expm1}(\hat{z})$$

---

## 2. End-to-End System Architecture

```
Raw Ames CSV (2,930 × 82)
          │
          ▼
[Outlier Removal] ──> Drop 5 houses > 4,000 sq ft (De Cock criterion)
          │
          ▼
[Row-wise Featurization] ──> fill_absent (None/0) + Ordinal Mappings + 12 Domain Features
          │
          ▼
[Stratified 80/20 Split] ──> Quintile stratification of SalePrice (Seed 42)
          │
   ┌──────┴──────────────────────────────────────┐
   ▼ (80% Train: 2,340 houses)                   ▼ (20% Held-out Test: 585 houses)
[Pipeline Preprocessor]                          │ (Untouched until final evaluation)
  - Numeric: Median Impute + StandardScaler      │
  - Categorical: Mode Impute + OneHotEncoder     │
          │                                      │
          ▼                                      │
[Model Zoo (9 Architectures)]                    │
  - Ridge, PCA+Ridge, Decision Tree,             │
    Random Forest, AdaBoost, GBM,                │
    XGBoost, LightGBM, CatBoost                  │
          │                                      │
          ▼                                      │
[RandomizedSearchCV (5-Fold CV on Train)]       │
          │                                      │
          ▼                                      │
[Fitted Pipelines & Hyperparameters] ────────────┼──────────┐
          │                                      │          │
          ▼                                      ▼          │
[Test Set Evaluation & Benchmarking] <───────────┘          │
  - RMSE, MAE, MAPE, R², RMSLE, Latency, Size               │
          │                                                 │
          ▼                                                 │
[Deep Empirical Analyses]                                   │
  - Analysis A: Ablation (Group, Top-k MI, PCA sweep)       │
  - Analysis B: Visualizations (t-SNE, 2D PCA, Residuals)   │
  - Analysis C: Efficiency (Pareto frontier, footprint)     │
  - Analysis F: Interpretability (SHAP, Permutation, PDP)    │
          │                                                 │
          ▼                                                 │
[Model Serialization & Artifact Storage]                    │
  - models/*.joblib + models/metadata.json                  │
          │                                                 │
          ▼                                                 │
[Serving Layers] <──────────────────────────────────────────┘
  ├─ FastAPI Web Application (CasaCast: webapp/server.py + HTML/JS)
  └─ Streamlit Analyst Dashboard (app/streamlit_app.py)
```

---

## 3. File-by-File Repository Walkthrough

### Root Directory
- **`PLAN.md`**: The master blueprint outlining project milestones, rubric coverage, team responsibilities, and viva defense talking points.
- **`README.md`**: High-level technical overview, benchmark leaderboard, setup commands, and architectural summary.
- **`requirements.txt`**: Pinned external dependencies (numpy, pandas, scikit-learn, xgboost, lightgbm, catboost, shap, fastapi, uvicorn, streamlit, plotly, seaborn).
- **`.gitignore`**: Excludes virtual environments (`.venv`), Python cache (`__pycache__`), and temporary runtime files.

### Configuration & Utilities (`src/`)
- **`src/config.py`**:
  - Central source of truth for filesystem paths (`RAW_CSV`, `MODELS_DIR`, `REPORTS_DIR`, `FIG_DIR`).
  - Global random seeds (`RANDOM_STATE = 42`), test partition ratio (`TEST_SIZE = 0.2`), cross-validation folds (`CV_FOLDS = 5`), and tuning budget (`N_ITER_SEARCH = 15`).
- **`src/metrics.py`**:
  - Implements `regression_report(y_log_true, y_log_pred)`.
  - Takes natural-log targets, computes exponents (`expm1`), and calculates:
    - Root Mean Squared Error (**RMSE**) in USD.
    - Mean Absolute Error (**MAE**) in USD.
    - Mean Absolute Percentage Error (**MAPE %**).
    - Coefficient of Determination (**$R^2$**).
    - Root Mean Squared Logarithmic Error (**RMSLE**) directly on the log scale.
- **`src/plotting.py`**:
  - Standardizes Matplotlib and Seaborn aesthetics across all 18+ generated diagnostic figures.
  - Defines a unified color palette (`PALETTE`), disables distracting top/right spines, and configures automatic high-DPI saving via `save(fig, name)`.
- **`src/artifacts.py`**:
  - Cached loaders (`load_meta()`, `load_model(name)`) utilizing Python's `@lru_cache` to minimize disk I/O.
  - Implements `predict_price(pipe, raw_rows)` and `raw_partial_dependence()`, ensuring that when an input variable is perturbed in what-if experiments, all derived engineered columns (`TotalSF`, `QualxArea`, etc.) are dynamically recomputed.

### Data Processing & Exploratory Analysis (`src/`)
- **`src/data.py`**:
  - *Data Ingestion*: `load_raw()` strips column spaces/slashes for tidy naming.
  - *Outlier Pruning*: `remove_outliers()` drops 5 houses exceeding 4,000 sq ft.
  - *Missing Value Categorization*: Differentiates structural absence from random missingness.
  - *Feature Engineering*: `featurize()` generates 12 domain features and maps 19 ordinal variables.
  - *ColumnTransformer*: `build_preprocessor()` builds the leakage-free imputer/scaler/one-hot pipeline.
  - *Dataset Splitting*: `get_data()` executes an 80/20 train/test stratified split based on target price quintiles.
  - *UI Defaults*: `ui_defaults()` computes training-set medians and modes to populate web forms.
- **`src/eda.py`**:
  - Standalone script producing 7 visual diagnostic figures (`reports/figures/eda_*.png`) and `reports/eda_summary.md`.
  - Analyzes target distribution skewness, column missingness percentages, Pearson correlation rankings, collinearity heatmaps, and neighborhood price distributions.

### Modeling & Training Pipeline (`src/`)
- **`src/models.py`**:
  - Houses the model zoo dictionary (`MODEL_SPECS`).
  - Defines hyperparameter search spaces using continuous distributions (`scipy.stats.loguniform`, `uniform`, `randint`).
  - Provides `make_pipeline()` which chains preprocessing, optional PCA, and the estimator into an atomic scikit-learn `Pipeline`.
  - Provides `count_complexity()` to inspect model footprint (counting decision tree nodes or linear coefficients).
- **`src/train.py`**:
  - Main model orchestrator:
    1. Executes `RandomizedSearchCV` across all 9 models using 5-fold cross-validation on training data only.
    2. Refits best configurations on the entire training set.
    3. Evaluates models on the untouched 585-house test set.
    4. Measures batch throughput, single-row latency, and disk footprint.
    5. Serializes trained models to `models/<slug>.joblib` and writes `models/metadata.json`, `reports/benchmark.csv`, and `reports/test_predictions.csv`.
    6. Generates diagnostic plots for benchmark comparisons, efficiency trade-offs, and decision tree branching.

### In-Depth Scientific Analyses (`src/`)
- **`src/analysis_ablation.py` (Analysis A)**:
  - Assesses feature importance through rigorous ablation:
    - *A1 Leave-one-group-out*: Removes Size, Quality, Location, Age, Amenities, Building, Sale, or Engineered features.
    - *A2 Single-group-only*: Measures isolated explanatory power ($R^2$) of individual groups.
    - *A3 Feature engineering validation*: Gauges the value added by synthesized features.
    - *A4 Top-k mutual information selection*: Evaluates performance scaling from $k=3$ to $k=89$ features.
    - *A5 PCA component sweep*: Measures how dimensionality reduction impacts linear vs. tree-based models.
- **`src/analysis_viz.py` (Analysis B)**:
  - Generates comprehensive visualizations:
    - *B1 Class separation*: 2D PCA and t-SNE projections colored by price tiers.
    - *B2 Predictions vs. Actuals*: 9-panel scatter plots showing goodness-of-fit.
    - *B3 Residual diagnostics*: Tests for homoscedasticity and normality.
    - *B4 Error segmentation*: Breakdowns by price quintile and neighborhood.
    - *B5 Residual cross-correlation*: Quantifies error overlap across diverse model families and identifies the hardest houses.
- **`src/analysis_interpret.py` (Analysis F)**:
  - Unpacks the "black box":
    - *F1 Permutation feature importance*: Shuffles features on the test set to evaluate global impact.
    - *F2 SHAP analysis*: Leverages `shap.TreeExplainer` and `shap.LinearExplainer` to calculate exact Shapley attributions across models.
    - *F3 Local waterfall explanations*: Visualizes positive and negative forces driving predictions on specific cheap and luxury homes.
    - *F4 Partial Dependence (PDP) & Individual Conditional Expectation (ICE)*: Traces non-linear price responses across raw feature ranges.

### Serving & User Interfaces (`src/`, `webapp/`, `app/`)
- **`src/inference.py`**:
  - The shared headless inference engine used by both web applications.
  - Guarantees data coherence via `make_house()`.
  - Calculates empirical 80% error confidence intervals (`residual_bands()`).
  - Finds comparable historical sales (`comparables()`) and computes multi-model what-if sweeps (`what_if()`).
- **`webapp/server.py`**:
  - Production-grade FastAPI backend exposing REST endpoints:
    - `GET /api/meta`: Returns dropdown options, default values, and model registry.
    - `POST /api/predict`: Live pricing, SHAP breakdown, consensus score, and comparables.
    - `POST /api/whatif`: Parameter sweep price response curves.
    - `GET /api/market`: Neighborhood-level aggregates and historical trends.
    - `GET /api/benchmark`: Sortable benchmark leaderboard.
    - `GET /api/insights`: Markdown reports and figure metadata.
    - `POST /api/batch`: High-throughput CSV prediction with automated missing-column imputation.
- **`webapp/static/` (`index.html`, `styles.css`, `app.js`)**:
  - Custom, responsive single-page application (SPA) built with modern CSS variables, vanilla ES6 JavaScript, and local offline Plotly.js charts.
- **`app/streamlit_app.py`**:
  - Alternative interactive dashboard designed for data analysts, featuring interactive sliders, Plotly distributions, and raw data filtering.

---

## 4. Data Engineering & Preprocessing Deep Dive

Data quality and leakage prevention are the most critical determinants of real-world regression performance.

### 1. Documented Outlier Pruning
In the dataset's foundational paper (*De Cock, 2011*), the author explicitly warns:
> "There are five houses that have more than 4,000 square feet of living area... three of them were partial sales, tax-exempt transactions, or unusual sales that fall far below the regression line."

If left unhandled, these massive houses distort squared-error loss functions, pulling regression planes upward. In `src/data.py`, `remove_outliers()` drops houses where `GrLivArea > 4000`, reducing the dataset from 2,930 to **2,925 observations**.

### 2. Structural Absence vs. Genuine Missingness
A common pitfall in tabular data is treating all `NaN` / `NA` values identically. In Ames Housing, missingness falls into two fundamentally distinct categories:

1. **Structural Absence ($NA \implies$ "Feature Does Not Exist")**:
   - For 15 categorical features (`PoolQC`, `MiscFeature`, `Alley`, `Fence`, `FireplaceQu`, `GarageType`, `GarageFinish`, `GarageQual`, `GarageCond`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`, `MasVnrType`), an `NA` signifies the property lacks the amenity. Filling these with the mode would falsely assign garages or pools to homes without them! They are systematically replaced with `"None"`.
   - For 9 numeric features (`MasVnrArea`, `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `BsmtFullBath`, `BsmtHalfBath`, `GarageCars`, `GarageArea`), `NA` means 0 square feet or 0 count. They are filled with `0`.
2. **Missing at Random ($NA \implies$ "Unknown Value")**:
   - `LotFrontage` (linear feet of street connected to property) is missing in 17% of homes. These lots certainly have street frontage; the surveyor simply didn't record it. This column is **not** filled in `featurize()`; it is left as `NaN` and imputed within the scikit-learn pipeline using the **training median**.

### 3. Ordinal Encoding
Many categorical features represent explicit physical hierarchies:
$$\text{Poor (Po)} < \text{Fair (Fa)} < \text{Typical (TA)} < \text{Good (Gd)} < \text{Excellent (Ex)}$$
One-hot encoding these would destroy their natural ordering and inflate dimensionality. Instead, 19 ordinal features are deterministically mapped to integers (e.g., $Ex \to 5, Gd \to 4, TA \to 3, Fa \to 2, Po \to 1, None \to 0$). This allows tree algorithms to split on thresholds (e.g., $\text{KitchenQual} \ge 4$) and linear models to learn monotonic slopes.

### 4. Domain Feature Engineering
Thirteen domain features were synthesized to encode physical interactions that a linear model cannot inherently capture:
- **`TotalSF`** $= \text{TotalBsmtSF} + \text{1stFlrSF} + \text{2ndFlrSF}$: Total usable interior space across all levels.
- **`HouseAge`** $= \max(0, \text{YrSold} - \text{YearBuilt})$: Effective structure age at time of sale.
- **`RemodAge`** $= \max(0, \text{YrSold} - \text{YearRemodAdd})$: Years since last major modernization.
- **`IsRemodeled`** $= \mathbb{I}(\text{YearRemodAdd} \neq \text{YearBuilt})$: Binary indicator of remodeling history.
- **`TotalBath`** $= \text{FullBath} + 0.5 \times \text{HalfBath} + \text{BsmtFullBath} + 0.5 \times \text{BsmtHalfBath}$: Total hygiene capacity weighted by fixture scale.
- **`TotalPorchSF`** $= \text{WoodDeckSF} + \text{OpenPorchSF} + \text{EnclosedPorch} + \text{3SsnPorch} + \text{ScreenPorch}$: Total outdoor relaxation footprint.
- **`QualxArea`** $= \text{OverallQual} \times \text{GrLivArea}$: Multiplicative interaction between size and material grade (one of the strongest predictors in the entire dataset, $r = 0.84$).
- **Indicator Flags**: `HasGarage`, `HasBsmt`, `HasFireplace`, `HasPool`, `Has2ndFlr` (sparse binary flags).

### 5. Leakage-Free Pipeline Architecture
Data leakage occurs when information from outside the training fold influences feature transformations.
- **Row-wise transformations** in `featurize()` (ordinal mapping, column sums, age subtractions) are strictly deterministic; no statistics are learned from the dataset.
- **Statistical transformations** are packaged inside an `sklearn.compose.ColumnTransformer`:
  - **Numeric Pipeline**: `SimpleImputer(strategy="median")` $\to$ `StandardScaler()`
  - **Categorical Pipeline**: `SimpleImputer(strategy="most_frequent")` $\to$ `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)`
- When cross-validation runs, the `ColumnTransformer` is fit **only on training folds**. Medians, standard deviations, and one-hot frequency thresholds are never exposed to validation or test rows.
- Total feature space expands from 89 raw/engineered columns to **224 encoded numerical inputs**.

### 6. Stratified Partitioning
Because real estate prices vary widely, standard random splitting can create imbalanced price distributions between partitions. The pipeline applies stratified sampling:
$$\text{Strata} = \text{qcut}(\text{SalePrice}, q=5)$$
This divides homes into 5 equal price quintiles, guaranteeing that both the training set (2,340 houses) and the held-out test set (585 houses) mirror identical price distributions.

---

## 5. Mathematical Foundations & Theoretical Principles

### 1. Log Target Transformation: Theory & Proof
Raw home prices exhibit severe right-skewness ($\text{skew} = 1.74$). Modeling raw prices directly leads to **heteroscedasticity** (residual variance grows proportionally with home price).

#### Mathematical Formulation
We apply the natural logarithm transformation:
$$z_i = \ln(1 + y_i) \quad \iff \quad y_i = \exp(z_i) - 1$$
Why does this fundamentally alter model optimization?
Consider squared error in the transformed log-space:
$$\mathcal{L}_{\log} = \frac{1}{2} (\ln \hat{y} - \ln y)^2 = \frac{1}{2} \left( \ln \frac{\hat{y}}{y} \right)^2$$
Let $\hat{y} = y(1 + \epsilon)$, where $\epsilon = \frac{\hat{y} - y}{y}$ is the **relative percentage error**. By Taylor series expansion:
$$\ln(1 + \epsilon) = \epsilon - \frac{\epsilon^2}{2} + \mathcal{O}(\epsilon^3)$$
Substituting back:
$$\mathcal{L}_{\log} \approx \frac{1}{2} \epsilon^2 = \frac{1}{2} \left( \frac{\hat{y} - y}{y} \right)^2$$
**Key Proof Insight**: Minimizing squared error in the logarithmic domain is mathematically equivalent to minimizing **relative percentage error** in dollar space!
- On raw dollars, a $\$30,000$ error on a $\$100,000$ starter home ($30\%$ error) is penalized identically to a $\$30,000$ error on a $\$600,000$ mansion ($5\%$ error).
- On log-transformed targets, a $10\%$ error incurs identical penalty regardless of price tier, stabilizing variance across the spectrum. Skew drops from $+1.74$ to **$-0.01$** (near-perfect Gaussian bell curve).

---

### 2. Evaluation Metrics Formalized
For actual dollar values $y_i$ and model predictions $\hat{y}_i$ across $n$ test houses:

1. **Root Mean Squared Error (RMSE)**:
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2}$$
   Measures standard deviation of residuals in USD. Because residuals are squared, RMSE heavily penalizes large outlier errors.

2. **Mean Absolute Error (MAE)**:
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$$
   Represents the expected dollar deviation of a price prediction. More robust to extreme anomalies than RMSE.

3. **Mean Absolute Percentage Error (MAPE %)**:
   $$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^n \left| \frac{y_i - \hat{y}_i}{y_i} \right|$$
   The most intuitive business metric. Tells buyers and realtors the expected percentage deviation of the valuation.

4. **Coefficient of Determination ($R^2$)**:
   $$R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$$
   Quantifies the proportion of target variance explained by model predictors relative to a trivial mean baseline ($\bar{y}$).

5. **Root Mean Squared Logarithmic Error (RMSLE)**:
   $$\text{RMSLE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (\ln(1 + y_i) - \ln(1 + \hat{y}_i))^2}$$
   The exact metric optimized during training folds.

---

## 6. Machine Learning Models & Algorithms Under the Hood

The project benchmarks nine diverse algorithms spanning five distinct learning paradigms:

### 1. Ridge Regression (L2 Regularized Linear Model)
Linear regression models the target as an affine combination of inputs:
$$\hat{z} = \mathbf{w}^T \mathbf{x} + b$$
When feature count is high ($p = 224$) and predictors exhibit multicollinearity (e.g., `GrLivArea` vs. `TotRmsAbvGrd`), Ordinary Least Squares (OLS) produces unstable, high-variance weights. Ridge adds an $\ell_2$ penalty to the cost function:
$$\mathcal{L}_{\text{Ridge}}(\mathbf{w}) = \sum_{i=1}^n (z_i - \mathbf{w}^T \mathbf{x}_i)^2 + \alpha \|\mathbf{w}\|_2^2 = \|\mathbf{z} - \mathbf{X}\mathbf{w}\|_2^2 + \alpha \mathbf{w}^T \mathbf{w}$$
Setting the gradient $\nabla_{\mathbf{w}} \mathcal{L} = 0$ yields the analytical closed-form solution:
$$\mathbf{w}^* = (\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})^{-1} \mathbf{X}^T \mathbf{z}$$
The matrix $(\mathbf{X}^T \mathbf{X} + \alpha \mathbf{I})$ is guaranteed to be strictly positive-definite and invertible, shrinking non-essential weights toward zero while preserving all features.

---

### 2. Principal Component Analysis + Ridge (PCA $\to$ Ridge)
PCA performs an orthogonal linear basis transformation to eliminate multicollinearity.
1. Given standardized data matrix $\mathbf{Z} \in \mathbb{R}^{n \times p}$ ($\mu = 0, \sigma = 1$), compute the sample covariance matrix:
   $$\mathbf{C} = \frac{1}{n} \mathbf{Z}^T \mathbf{Z}$$
2. Solve the spectral eigenvalue decomposition:
   $$\mathbf{C} \mathbf{v}_j = \lambda_j \mathbf{v}_j$$
   where $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p \ge 0$ are eigenvalues (variance explained) and $\mathbf{v}_j$ are orthonormal eigenvectors (principal axes).
3. Select top $k$ components that explain $99\%$ cumulative variance:
   $$\frac{\sum_{j=1}^k \lambda_j}{\sum_{j=1}^p \lambda_j} \ge 0.99 \implies k = 108 \text{ components}$$
4. Project data onto subspace $\mathbf{Z}_{\text{pca}} = \mathbf{Z} \mathbf{V}_k$ and train Ridge regression on the orthogonal components.

---

### 3. Decision Tree Regressor (CART)
A single Decision Tree recursively partitions input space into $M$ orthogonal hyper-rectangles $R_1, R_2, \dots, R_M$.
At node $j$, the algorithm searches over all available features $k$ and split thresholds $s$ to maximize **variance reduction**:
$$\Delta \text{Var} = \text{Var}(S) - \left( \frac{|S_L|}{|S|} \text{Var}(S_L) + \frac{|S_R|}{|S|} \text{Var}(S_R) \right)$$
where prediction in terminal region $R_m$ is the mean training value:
$$\hat{c}_m = \frac{1}{|R_m|} \sum_{i \in R_m} z_i$$
- **Pros**: Fast, highly interpretable, requires no data scaling.
- **Cons**: High variance, piecewise-constant step functions, prone to severe overfitting without pruning.

---

### 4. Random Forest (Bootstrap Aggregation + Feature Subsampling)
Random Forest counters the high variance of individual decision trees through **bagging** (Bootstrap Aggregation) and random feature subspace selection.
1. For $b = 1, \dots, B$ (where $B = 457$ trees):
   - Sample $n$ instances with replacement from training data (bootstrap sample $\mathcal{D}_b$).
   - Grow an unpruned deep tree $T_b$.
   - At every split, restrict feature candidates to a random subset $m \approx 0.2 \cdot p$.
2. Ensemble prediction is the average across all trees:
   $$\hat{f}_{\text{RF}}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^B T_b(\mathbf{x})$$

#### Theoretical Variance Reduction
For $B$ identical trees each with individual variance $\sigma^2$ and pairwise correlation $\rho$:
$$\text{Var}(\hat{f}_{\text{RF}}) = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2$$
As $B \to \infty$, the second term approaches zero, leaving $\rho \sigma^2$. Random feature subsampling forces trees to split on different variables, dramatically lowering $\rho$ and reducing total ensemble variance. However, bagging **cannot reduce structural bias**.

---

### 5. Boosting Algorithms (Sequential Gradient Descent in Function Space)
Unlike bagging (where trees train in parallel), **boosting trains trees sequentially**, where each new tree directly corrects the residual errors made by preceding trees:
$$f_M(\mathbf{x}) = \sum_{m=1}^M \eta h_m(\mathbf{x})$$
where $\eta \in (0, 1]$ is the shrinkage learning rate and $h_m(\mathbf{x})$ is a base learner.

#### Five Boosting Implementations Benchmarked:
1. **AdaBoost Regressor**:
   - Updates instance probability distribution based on relative loss ($L_i = |z_i - \hat{z}_i|^2 / \max |z_i - \hat{z}_i|^2$).
   - Employs deeper estimators (max depth 7) and combines predictions via weighted median.
2. **Gradient Boosting Machine (GBM / Scikit-Learn)**:
   - Formulates boosting as gradient descent where target of tree $m$ is the pseudo-residual:
     $$r_{im} = -\left[ \frac{\partial \mathcal{L}(z_i, f(\mathbf{x}_i))}{\partial f(\mathbf{x}_i)} \right]_{f = f_{m-1}} = z_i - f_{m-1}(\mathbf{x}_i)$$
   - Fits regression trees to pseudo-residuals and performs line search for optimal leaf weights.
3. **XGBoost (Extreme Gradient Boosting)**:
   - Uses a **second-order Taylor expansion** of the loss function:
     $$\mathcal{L}^{(m)} \approx \sum_{i=1}^n \left[ g_i h_m(\mathbf{x}_i) + \frac{1}{2} h_i h_m^2(\mathbf{x}_i) \right] + \Omega(h_m)$$
     where $g_i = \partial_{\hat{z}} \mathcal{L}$ (gradient), $h_i = \partial_{\hat{z}}^2 \mathcal{L}$ (Hessian), and $\Omega(T) = \gamma T + \frac{1}{2}\lambda \sum w_j^2$ penalizes tree complexity.
   - Evaluates split candidates using optimal gain formula:
     $$\text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$
   - Employs histogram binning (`tree_method="hist"`).
4. **LightGBM (Light Gradient Boosting Machine)**:
   - Grows trees **leaf-wise (best-first)** rather than level-wise, splitting the single leaf that produces maximum loss reduction.
   - Replaces continuous sorting with discrete integer histogram bins.
5. **CatBoost (Categorical Boosting)**:
   - Constructs **oblivious (symmetric) decision trees**, meaning every node at depth $d$ shares the exact same feature and split threshold.
   - Converts tree evaluation into bitwise index lookups:
     $$\text{Index} = \sum_{d=0}^{D-1} 2^d \cdot \mathbb{I}(x_{j_d} > s_d)$$
     This prevents overfitting on small datasets, enables lightning-fast SIMD CPU evaluation, and delivers state-of-the-art tabular accuracy.

---

## 7. Empirical Benchmark & Leaderboard Analysis

All 9 models were tuned via 5-fold cross-validation on the 2,340-house training split and evaluated on the untouched **585-house held-out test split**:

| Rank | Model Architecture | Learning Paradigm | 5-Fold CV RMSLE | Test RMSE ($) | Test MAE ($) | Test MAPE (%) | Test $R^2$ | Single-Row Latency | Disk Size | Complexity |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 | **CatBoost** | Boosting (Oblivious Trees) | **0.1131 ± 0.009** | **$17,986** | **$11,248** | **6.87%** | **0.9490** | 4.26 ms | 285 KB | 74,718 nodes |
| 🥈 | **Gradient Boosting** | Boosting (Stochastic GBM) | 0.1147 ± 0.011 | $18,245 | $11,664 | 7.06% | 0.9475 | 4.13 ms | 874 KB | 34,603 nodes |
| 🥉 | **Ridge (baseline)** | Linear ($\ell_2$ Regularized) | 0.1156 ± 0.010 | $18,256 | $12,543 | 7.62% | 0.9475 | 3.93 ms | **7.8 KB** | 224 coefs |
| 4 | **LightGBM** | Boosting (Leaf-wise Hist) | 0.1151 ± 0.010 | $18,689 | $11,897 | 7.20% | 0.9449 | 4.20 ms | 276 KB | 14,418 nodes |
| 5 | **XGBoost** | Boosting (2nd-Order Taylor) | 0.1143 ± 0.008 | $18,738 | $12,044 | 7.24% | 0.9446 | 4.08 ms | 683 KB | 46,977 nodes |
| 6 | **PCA + Ridge** | Dimension Reduction + Linear | 0.1188 ± 0.009 | $18,899 | $12,949 | 7.79% | 0.9437 | 4.22 ms | 193 KB | 108 PCs |
| 7 | **Random Forest** | Bagging (Bootstrap Forests) | 0.1287 ± 0.013 | $20,158 | $13,066 | 7.85% | 0.9359 | 17.89 ms | 23.4 MB | 1,317,345 nodes |
| 8 | **AdaBoost** | Boosting (Adaptive Reweight) | 0.1333 ± 0.008 | $21,398 | $14,920 | 8.89% | 0.9278 | 17.44 ms | 1.5 MB | 66,372 nodes |
| 9 | **Decision Tree** | Single CART Tree | 0.1673 ± 0.006 | $29,965 | $19,882 | 11.88% | 0.8584 | **3.95 ms** | 13 KB | 275 nodes |

### Critical Technical Takeaways
1. **CatBoost is the Overall Champion**: Achieves the lowest RMSE ($17,986) and lowest MAPE (6.87%). Its symmetric tree structure prevents overfitting on subtle interactions.
2. **The Power of Feature Engineering (Ridge vs. Ensembles)**:
   - Ridge regression achieves an RMSE of **$18,256**—within **1.5%** of the most sophisticated gradient boosted tree!
   - It trains in **0.06 seconds** (60× faster than CatBoost) with a microscopic model footprint of **7.8 KB**.
   - *Why?* Linear models struggle with interactions like $\text{Quality} \times \text{Size}$. Because we explicitly engineered `QualxArea`, `TotalSF`, and `TotalBath` into the input matrix, Ridge captured these non-linear effects effortlessly!
3. **Bagging vs. Boosting Paradox**:
   - Random Forest generated **1,317,345 tree nodes** across 457 trees, consuming **23.4 MB** on disk, yet lagged behind CatBoost by over $\$2,170$ RMSE.
   - Bagging only averages independent deep estimators to dampen variance; it cannot systematically eliminate underlying bias. Boosting builds trees sequentially to directly erase residuals.
4. **Decision Tree Underperformance**:
   - A single tree suffers high variance and rigid axis-aligned cuts ($RMSE = \$29,965, R^2 = 0.8584$), serving as the ideal performance floor.

---

## 8. The Four Deep In-House Analyses (Rubric Coverage)

Beyond standard benchmarking, the project carries out four comprehensive scientific analyses:

### Analysis A: Feature Ablation & Dimensionality
Conducted in `src/analysis_ablation.py` across all models:

```
A1: Leave-One-Group-Out (% RMSLE Increase)
   − Size:        ████████████████████████ +23.4% (Catastrophic degradation)
   − Quality:     ██████ +5.7%
   − Location:    ███ +3.1%
   − Age:         ██ +2.1%
   − Engineered:  ██ +2.1%
   − Sale Cond:   ██ +2.0%
   − Building:    ▌ +0.2%
   − Amenities:   -0.4% (Noise reduction)

A2: Explanatory Power of Isolated Groups (Test R²)
   Only Size:        ██████████████████ 0.889 (Size alone explains 89% of variance!)
   Only Quality:     ████████████████ 0.819
   Only Location:    ████████████ 0.619
   Only Building:    ████████████ 0.609
   Only Amenities:   ████████████ 0.601
   Only Age:         ████████ 0.410
   Only Sale Cond:   ███ 0.169
```

- **A4: Top-$k$ Mutual Information**:
  - We calculated Shannon Mutual Information:
    $$I(X; Y) = \iint p(x, y) \log \frac{p(x, y)}{p(x)p(y)} \, dx \, dy$$
  - Top 3 features (`QualxArea`, `OverallQual`, `TotalSF`) yield an average RMSE of $\$29,358$.
  - Accuracy improves monotonically as $k$ expands: $k=10 \to \$23,801$, $k=35 \to \$21,497$, $k=89 \to \$20,103$.
- **A5: PCA Sweep & The Tree-Splitting Dilemma**:
  - A scree plot reveals that **61 principal components** capture $95\%$ of variance, and **108 components** capture $99\%$.
  - *The Tree Dilemma*: PCA preserves Ridge performance ($18,256 \to 18,502$), but **severely degrades tree models** (CatBoost worsens from $\$17,816$ to $\$20,765$; Random Forest worsens from $\$20,386$ to $\$24,399$).
  - *Mathematical Cause*: Decision trees make axis-aligned cuts ($x_j \le \theta$). Principal components are dense linear combinations of all 224 one-hot and scaled features. Rotating the coordinate space destroys the clean, sparse thresholds that decision trees exploit.

---

### Analysis B: Data & Prediction Visualization
Conducted in `src/analysis_viz.py`:
- **B1 Class Separation**:
  - Projecting the 224-dimensional space onto 2D PCA demonstrates that **PC1 correlates $r = 0.93$ with log sale price**! The primary axis of variance in real estate is fundamentally house scale and quality.
  - t-SNE projections show clean topological separation between Budget and Luxury tiers, with intermediate tiers forming a continuous gradient.
- **B2 & B3 Residual Diagnostics**:
  - Scatter plots of residuals vs. predicted values exhibit an even, horizontal band centered at 0 with no funnel shape, confirming that the logarithmic transformation completely resolved heteroscedasticity.
- **B4 Error Segmentation**:
  - Models achieve their lowest percentage error in the **Lower-Mid tier (6.2% MAPE)**.
  - Percentage errors peak in the **Budget tier (13.4% MAPE)**. Starter homes exhibit high relative price volatility from cosmetic condition, unrecorded structural defects, or foreclosures.
  - Hardest geographic zones: *IDOTRR (Iowa DOT & Rail Road)*, *OldTown*, and *Edwards* (older neighborhoods with high remodeling variance).
- **B5 Residual Cross-Correlation & Hardest Houses**:
  - Inter-model residual correlation is exceptionally high (**median $r = 0.84$**). All models make errors on the exact same houses!
  - Inspecting the top 10 hardest houses (`reports/hardest_houses.csv`) reveals that **50% were non-normal transactions** (abnormal foreclosures, court-ordered liquidations, or family sales at artificially deflated prices that physical property attributes cannot explain).

---

### Analysis C: Computational Efficiency & Pareto Frontier
Conducted in `src/train.py`:
- **Pareto Optimal Frontier**: A model is Pareto-optimal if no other model is simultaneously faster to train and more accurate.
  - **Ridge (baseline)**: Optimal for ultra-low latency and minimal compute (0.06 s fit time, 7.8 KB).
  - **Gradient Boosting**: Mid-tier balance (1.03 s fit time, $\$18,245$ RMSE).
  - **CatBoost**: Top-tier accuracy champion (3.79 s fit time, $\$17,986$ RMSE).
- Non-Pareto models: Random Forest (3.08 s, 23.4 MB, worse RMSE) and AdaBoost (6.66 s, slow convergence).

---

### Analysis F: Interpretability & Explainability (SHAP & PDP)
Conducted in `src/analysis_interpret.py`:

#### 1. Model-Agnostic Permutation Feature Importance
Permutes feature $j$ across test instances ($X_{\text{perm}}^{(j)}$) and records the loss inflation:
$$\Delta \text{RMSLE} = \text{Score}(X_{\text{perm}}^{(j)}, y) - \text{Score}(X, y)$$
The top 5 most critical features across all 9 models: `QualxArea`, `TotalSF`, `HouseAge`, `LotArea`, and `OverallCond`.

#### 2. SHAP (Shapley Additive exPlanations)
Rooted in cooperative game theory (Lloyd Shapley, 1953), the Shapley value distributes the total payout (prediction minus base value) fairly among all feature "players":
$$\phi_j = \sum_{S \subseteq \mathcal{F} \setminus \{j\}} \frac{|S|!(|\mathcal{F}| - |S| - 1)!}{|\mathcal{F}|!} \left[ f(S \cup \{j\}) - f(S) \right]$$
- **Efficiency Property**: The sum of SHAP values plus base value equals the exact log prediction:
  $$\hat{z}(\mathbf{x}) = \phi_0 + \sum_{j=1}^p \phi_j(\mathbf{x})$$
- **Findings**:
  - In single Decision Trees, attribution collapses into 1-2 dominant features (`QualxArea` accounts for $50\%$ of all attribution).
  - Ensembles and regularized linear models distribute attribution across multiple correlated signals, improving real-world robustness.
  - In local waterfalls, positive SHAP contributions (high square footage, prime neighborhood) push prices above baseline, while negative contributions (older roof, unpaved drive) pull prices down.

#### 3. Partial Dependence (PDP) & ICE
Partial dependence calculates the expected marginal effect of feature $S$ while marginalizing over all other features $C$:
$$\bar{f}_S(x_S) = \frac{1}{n} \sum_{i=1}^n f(x_S, \mathbf{x}_{C}^{(i)})$$
- **`OverallQual`**: Stepping from grade 1 to 10 more than doubles predicted price ($+126\%$ in CatBoost, from $\$109\text{k}$ to $\$247\text{k}$). In Decision Trees, the response is a coarse, jagged step function ($+500\%$).
- **`GrLivArea`**: Moving from 600 to 3,500 sq ft increases value by $+53\%$.
- **`GarageCars`**: Increasing capacity from 0 to 4 cars in isolation yields only a modest $+5\%$ gain when `GarageArea` is held constant, proving that correlated variables share attribution.

---

## 9. Deployment & User Interfaces

CasaCast provides two production interfaces for exploring predictions:

### 1. CasaCast Web Application (`webapp/`)
A responsive full-stack platform built with **FastAPI** and a custom **HTML5/ES6/CSS3** frontend.
- **Estimate Page**:
  - 25 intuitive controls with live synchronization.
  - Preset profiles: *Starter Home*, *Family Home*, *Luxury Estate*.
  - Live 80% confidence interval derived from test-set error percentiles:
    $$[\hat{y} \cdot e^{\delta_{10}}, \, \hat{y} \cdot e^{\delta_{90}}]$$
  - Real-time waterfall chart showing the top 10 positive and negative SHAP drivers.
  - K-Nearest Neighbors lookup identifying 6 closest historical sales in the same neighborhood.
- **What-If Simulator**: Sweeps an attribute across a dynamic grid, recomputes derived features, and overlays response curves for multiple models.
- **Market Explorer**: Interactive scatter plots of living area vs. price with neighborhood filtering.
- **Model Leaderboard**: Interactive sorting and Pareto efficiency charts.
- **Batch Processing**: Drag-and-drop CSV upload supporting up to 5,000 houses with automated missing-column fallback and downloadable predictions.

### Coherence Guarantee via `make_house()`
When a user manipulates form inputs, interdependent real estate attributes are kept strictly coherent in `src/inference.py`:
- If `TotalBsmtSF == 0`: Basement bathrooms, finish square footage, and quality are automatically forced to `0` and `"None"`.
- If `GarageCars == 0`: `GarageArea` is set to `0` and finish/condition set to `"None"`.
- Living area is strictly enforced: $\text{GrLivArea} = \text{1stFlrSF} + \text{2ndFlrSF}$.
- Remodel year cannot precede construction year: $\text{YearRemodAdd} = \max(\text{YearRemodAdd}, \text{YearBuilt})$.

### 2. Streamlit Analyst Dashboard (`app/streamlit_app.py`)
A multi-page analytical dashboard offering interactive slicing, Plotly distributions, and raw data exploration for data scientists.

---

## 10. Viva & Technical Interview Guide

Here are concise, high-impact answers to anticipated technical questions:

### Q1: Why did you model $\log(\text{SalePrice})$ instead of raw dollars?
> "SalePrice is heavily right-skewed ($\text{skew} = 1.74$) and exhibits heteroscedasticity—dollar errors scale with property value. By optimizing on $\log(1 + y)$, minimizing squared error mathematically approximates minimizing relative percentage error ($\frac{\hat{y}-y}{y}$). This stabilizes residual variance across all price tiers and normalizes the target distribution ($\text{skew} = -0.01$)."

### Q2: Why did CatBoost beat Random Forest by over $2,000 RMSE?
> "Random Forest uses bagging: it trains independent deep trees on bootstrap samples to reduce variance, but it cannot reduce structural bias. CatBoost uses gradient boosting: it builds trees sequentially, where each new tree fits the negative gradient of the loss function to systematically eliminate residual errors. Furthermore, CatBoost's oblivious (symmetric) trees act as an effective regularizer that prevents overfitting on noisy tabular interactions."

### Q3: Why is your Ridge baseline within 1.5% of CatBoost?
> "A linear model's primary limitation on tabular data is its inability to detect feature interactions. By engineering domain-specific features—specifically `QualxArea` ($\text{OverallQual} \times \text{GrLivArea}$), `TotalSF`, and `TotalBath`—we explicitly provided the non-linear interactions directly to Ridge. Combined with standard scaling, median imputation, and log transformation, Ridge became a formidable benchmark while training 60× faster."

### Q4: Why did PCA hurt tree models but leave Ridge virtually unaffected?
> "PCA projects features onto orthogonal axes that maximize global variance. These principal components are dense linear combinations of all 224 input features. Decision trees rely on orthogonal, axis-aligned splits on individual, interpretable features (e.g., $\text{OverallQual} \ge 7$). Projecting onto dense linear combinations smears these clean thresholds across multiple dimensions, forcing trees to construct inefficient staircase approximations."

### Q5: How did you ensure zero data leakage in your preprocessing?
> "We split preprocessing into two layers: row-wise deterministic featurization (which learns no statistics and is safe before splitting) and an `sklearn.compose.ColumnTransformer`. The ColumnTransformer—including median imputers, standard scalers, and one-hot encoders—is placed inside an atomic pipeline and fit **strictly on training folds during cross-validation**. Test data remains completely untouched until final benchmark scoring."

### Q6: What are the main real-world limitations of this model?
> 1. **Temporal and Geographical Shift**: The data covers Ames, Iowa from 2006 to 2010. It cannot be used in other cities or modern economic regimes without retraining.
> 2. **Transaction Anomalies**: Certain sales (foreclosures, family transfers) close far below market value. Without unrecorded qualitative context, pure physical attributes cannot predict these prices accurately.
> 3. **Tree Extrapolation**: Tree-based ensembles are piecewise-constant estimators; they cannot extrapolate predictions for houses larger or newer than the bounds observed in the training distribution.

---
*CasaCast Project Documentation · Fully Verified & Tested.*
