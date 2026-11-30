# Phase 10 Analysis C — Computational Efficiency, Pareto Trade-Offs & Learning Curves

## 1. Benchmark Environment & Reproducibility Contract

All Phase 10 efficiency, scaling, and local-pooling benchmarks executed under identical frozen development data (`2019–2021` train `50,906` rows / `5-fold` OOF `34,201` rows; frozen `2022` evaluation `22,393` rows; `59` canonical predictors -> `172` preprocessed features; `pca = off`; `Box-Cox` target transformation; seed `42`; `protected_targets_opened = false`).

| Component | Exact Measured Environment |
|---|---|
| **OS / Architecture** | `Windows-11-10.0.26300-SP0` (`AMD64`) |
| **CPU & Thread Cap** | `13th Gen Intel(R) Core(TM) i7-1360P` (`12` cores, `16` logical), CLI capped at **`threadpool_limits(limits=2)`** |
| **System RAM / GPU** | `15.69 GB` physical RAM, CPU-only execution (no CUDA GPU) |
| **Runtime Versions** | `Python 3.13.14`, `numpy 2.5.5`, `pandas 3.1.1`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `lightgbm 4.7.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `shap 0.54.1`, `joblib 1.6.0` |
| **Timing Protocol** | `10` warmup calls + `200` repeated single-row calls (`p50`/`p95`/`mean`), `3` repeated cold-load + 1-row calls, batch sizes `100`, `1,000`, `5,000`, `22,393`; peak RSS via Windows `GetProcessMemoryInfo` |
| **Peak Working Set RSS** | `1,800.17 MB` (`1,887,617,024` bytes) in `analysis-efficiency`; `1,679.06 MB` (`1,760,616,448` bytes) in `learning-curve` |

---

## 2. Full Serving Footprint, Latency & Programmatic Pareto Frontiers

Measured from [`reports/efficiency.csv`](../efficiency.csv) and [`reports/phase10/pareto_frontier.csv`](pareto_frontier.csv). Note that **model complexity counts are family-specific and non-comparable across architectures** (`coefficients`, `tree_nodes`, `trees`, `constituent_sum`, `prior_lookup`). Under `total_serving_bytes` we measure both the raw estimator object and the complete serialized inference bundle (preprocessor + estimator + training extrema/power transform metadata).

| Model | Family | Complexity (`kind`) | Fit (s) | Estimator (B) | Full Serving (MB) | Cold+1 (ms) | Warm p50 (ms) | Warm p95 (ms) | Batch 22,393 (ms / rows·s⁻¹) | 2022 RMSLE | MAE ($) | Pareto Sets |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`huber_log_stack_top5`** *(provisional)* | `ensemble_provisional` | `359,346` (`constituent_sum`) | `95.54` | `9,367,042` | `8.607` | `285.86` | `68.19` | `75.28` | `1072.0` / `20,890` | **`0.431915`** | **`230,510`** | Latency, Size, Time |
| **`huber_log_stack_boost4`** *(lightweight)* | `ensemble_lightweight` | `5,604` (`constituent_sum`) | `79.25` | `539,551` | `0.534` | `71.47` | `41.57` | `46.88` | `753.5` / `29,720` | `0.433961` | `234,197` | Latency, Size, Time |
| **`gbm`** *(Phase 07 leader)* | `single_phase07` | `5,409` (`tree_nodes`) | `73.05` | `151,917` | `0.150` | `31.84` | `9.34` | `15.78` | `235.7` / `95,012` | `0.435374` | `247,240` | Latency, Size, Time |
| `forest` | `single_phase07` | `353,742` (`tree_nodes`) | `16.29` | `8,793,828` | `8.046` | `167.24` | `26.93` | `46.06` | `253.6` / `88,315` | `0.441242` | `265,644` | Time only |
| `xgboost` | `single_phase07` | `60` (`trees`) | `1.31` | `167,709` | `0.165` | `66.12` | `10.12` | `12.62` | `157.5` / `142,166` | `0.442009` | `268,060` | Time only |
| **`lightgbm`** | `single_phase07` | `60` (`trees`) | `0.71` | `107,849` | `0.108` | `20.91` | `9.33` | `11.58` | `187.8` / `119,239` | `0.442065` | `269,770` | Latency, Size, Time |
| **`catboost`** | `single_phase07` | `75` (`trees`) | `4.17` | `104,508` | `0.105` | `29.81` | `14.75` | `19.62` | `155.5` / `144,012` | `0.442772` | `269,699` | Size only |
| `baseline_comparables` | `phase06_baseline` | `0` (`prior_lookup`) | `0.00` | `0` | `0.000` | — | — | — | — | `0.462150` | `278,014` | Non-ML ref |
| **`ridge`** | `single_phase07` | `172` (`coefficients`) | `0.56` | `1,197` | **`0.0057`** | `26.41` | `9.58` | `15.51` | **`137.9` / `162,366`** | `0.466622` | `301,188` | Size, Time |
| **`tree`** | `single_phase07` | `667` (`tree_nodes`) | `1.54` | `21,009` | `0.023` | `13.78` | **`8.14`** | `11.03` | `169.3` / `132,230` | `0.468813` | `303,063` | Latency only |
| `pca_ridge` | `single_phase07` | `78` (`coefficients`) | `0.10` | `822` | `0.113` | `16.69` | `10.34` | `22.39` | `182.2` / `122,892` | `0.471839` | `305,357` | Time only |
| `baseline_local_median` | `phase06_baseline` | `0` (`prior_lookup`) | `0.00` | `0` | `0.000` | — | — | — | — | `0.477963` | `304,036` | Non-ML ref |
| `adaboost` | `single_phase07` | `3,634` (`tree_nodes`) | `53.06` | `110,874` | `0.100` | `41.84` | `16.21` | `23.93` | `418.5` / `53,504` | `0.513866` | `366,349` | Dominated |

### Key Trade-Offs Observed
1. **Why `tree` is NOT fastest on everything**: `tree` edges out warm single-row p50 (`8.14 ms` vs `lightgbm 9.33 ms`, `gbm 9.34 ms`, `ridge 9.58 ms`), primarily because `ColumnTransformer` preprocessing (~`8 ms` Python/pandas DataFrame coercion overhead per 1-row call) dominates single-row latency, whereas at batch `22,393`, `ridge` (`137.9 ms`, `162k rows/s`), `catboost` (`155.5 ms`, `144k rows/s`), and `xgboost` (`157.5 ms`) surpass `tree` (`169.3 ms`).
2. **Provisional Winner (`huber_log_stack_top5`) vs `huber_log_stack_boost4` vs Single `gbm`**:
   - Dropping `forest` (`8.046 MB`, `353,742` tree nodes) reduces serving bundle size by **`93.8%`** (`8.607 MB` -> `0.534 MB`), cold load+1 row latency by **`75%`** (`285.9 ms` -> `71.5 ms`), and warm single-row p50 by **`39%`** (`68.2 ms` -> `41.6 ms`), at a measured RMSLE cost of only `+0.00205` (`0.43396` vs `0.43192`).
   - Compared with single `gbm`, `huber_log_stack_top5` lowers `2022` MAE by **`$16,730`** (`$230,510` vs `$247,240`), reduces RMSLE by `-0.00346`, halves negative dollar bias (`-$56,480` vs `-$100,871`), and lifts `within_10pct` accuracy from `36.2%` to **`41.5%`**, at a `7.3x` warm latency cost (`68.2 ms` vs `9.34 ms`) and `57.6x` disk size (`8.61 MB` vs `0.15 MB`). Both remain fast enough (<`75 ms` p95 single row, `1.07s` for `22,393` rows) for interactive web serving, while keeping `forest`-free `boost4` documented as the low-footprint deployment option.

![Phase 10 Efficiency Pareto](figures/efficiency_pareto.png)

---

## 3. Learning Curves: Sample Size vs. Temporal Drift & Intra-NYC Locality

Measured from [`reports/learning_curve.csv`](../learning_curve.csv) and [`reports/phase10/borough_pooled_vs_local.csv`](borough_pooled_vs_local.csv).

1. **Legal Capacity & Explicit `N/A` Markers**: Development training partition before `2022` caps at **`50,906` rows** (`100%`). Grid points **`100,000`** (`1.96x`) and **`200,000`** (`3.93x`) exceed legal pre-2022 training capacity and are explicitly stamped `N/A_exceeds_legal_train_50906` without fabrication or 2023/2024 contamination.
2. **Sample-Count Scaling (`nested_stratified` preserving year × borough shares)**:
   - **`gbm`**: Improves steadily from `0.4519` (`3k`, `5.0s`) -> `0.4430` (`10k`, `15.7s`) -> `0.4377` (`25k`, `43.9s`) -> `0.4351` (`50k`, `112.3s` -> `50.9k` `0.4351`), showing smooth variance reduction before gradual flattening near `50k`.
   - **`ridge`**: Hits an early **high-bias floor** by `10k` rows (`0.4724` at `3k` -> `0.4685` at `10k` -> `0.4681` at `25k` -> `0.4666` at `50.9k`, only `-0.0019` across a `5x` sample increase), confirming linear underfitting on spatial/size interactions rather than insufficient sample size.
   - **`tree`**: Continues reducing variance as sample depth grows (`0.5244` at `3k` -> `0.4688` at `50.9k`) because tuned leaf size accommodates deeper partitioning at `50k`.
3. **Sample Size vs. Temporal Recency (`chronological_most_recent` vs `nested_stratified`)**:
   - Holding validation fixed on `2022` (`22,393` rows), training only on the **`12,726` most recent (`25%`) transactions** delivers **lower RMSLE, lower MAE, and smaller negative dollar bias** than all `50,906` stratified historical rows for `lightgbm` (`0.4398` vs `0.4421`, bias `-$99.6k` vs `-$149.2k`), `catboost` (`0.4400` vs `0.4419`), `xgboost` (`0.4407` vs `0.4417`), `ridge` (`0.4615` vs `0.4666`), and `forest` at `25,453` recent rows (`0.4387` vs `0.4417`). This proves that **`2019–2021` appreciation creates non-stationary temporal shift** where stale `2019` price levels offset pure sample-count gains unless explicitly down-weighted or calibrated (Phase 11).
4. **Intra-NYC Pooled vs. Borough-Specific Local Models** (*explicitly intra-NYC only; zero external-city transfer claims*):
   - **Manhattan (`452` train -> `243` val)** improves dramatically under local training across all families (`ridge` `0.6448` vs `0.7280` `-0.0832`; `lightgbm` `0.6625` vs `0.7098` `-0.0474`; `catboost` `0.6548` vs `0.7014` `-0.0466`) because Manhattan constitutes `<0.9%` of pooled NYC training rows and follows distinct multi-million valuation regimes.
   - **Queens** local `ridge` (`0.4249`, `R² = 0.3287`) avoids pooled `ridge`'s outlier blowup (`0.4489`, `R² = -4.580`!). Brooklyn (`-0.010` to `-0.020`) and Staten Island (`-0.002` to `-0.020`) also benefit modestly.
   - **Bronx (`5,578` train)** is the exception for gradient boosters: local `lightgbm` (`0.3990` vs `0.3955`, `+0.0035`), `xgboost` (`+0.0057`), and `catboost` (`+0.0083`, `R² = -0.229`) slightly **underperform** pooled citywide boosters because citywide pooling regularizes variance in sparser/noisier submarkets.

![Phase 10 Learning Curve and Local vs Pooled](figures/learning_curve.png)
