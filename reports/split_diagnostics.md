# Phase 04 split diagnostics

## Verified population and primary protocol

Phase 03 checkpoint 7f656b2 is an ancestor of this work. The prerequisite replay matched 106,270 unique transactions and 59 modelling features, including all ten Parquet checksums and frozen policy. The baseline suite passed 144 tests and 15 subtests.

| Frozen role | Years | Cleaned input | Purged from earlier role | Active primary |
|---|---|---:|---:|---:|
| Training | 2019–2021 | 54,267 | 3,361 | 50,906 |
| Independent validation | 2022 | 23,668 | 1,275 | 22,393 |
| Calibration | 2023 | 17,962 | 585 | 17,377 |
| Final test | 2024 | 10,373 | 0 | 10,373 |
| **Total** | **2019–2024** | **106,270** | **5,221** | **101,049** |

The primary evaluation estimates future sales on unseen parcels. Assign by actual sale date and retain all final rows. Reserve parcel groups in every later role, including groups attached to purged rows in that role. Purge earlier assignments that share a reserved group. Same-role repeat sales remain eligible. The parcel key groups multiple dwelling or deed identities conservatively. Renumbered lots and undocumented parcel genealogy can leave unresolved links. Use the borough and block prefix for spatial groups. External reports contain aggregates. Row-level hashes and transaction IDs remain local because parcel hashes are linkable.

The pre-calibration primary development split is 50,906 training and 22,393 validation, or 69.45% and 30.55% of active primary development. The four frozen calendar roles are unchanged. Strict earlier sale dates and whole-day boundaries are enforced. The additional embargo is zero days for fixed observable property features. Unknown DOF target publication times keep historical price aggregates disabled. A calendar split by sale date cannot by itself prove past sale prices were already public.

## Measured validation designs

| Expanding primary fold | Earlier training | Later evaluation | Evaluation window |
|---|---:|---:|---|
| 1 | 16,080 | 9,593 | July–December 2020 |
| 2 | 25,904 | 5,630 | January–March 2021 |
| 3 | 31,405 | 6,052 | April–June 2021 |
| 4 | 37,520 | 6,514 | July–September 2021 |
| 5 | 44,029 | 6,412 | October–December 2021 |

Primary tuning uses these five expanding windows, each with its own earlier parcel purge. The independent 2022 block remains available for later model selection. Once the model and preprocessing are locked, refitting on earlier development may use training and validation together under the protected parcel exclusions. Calibration provides separate data for its authorized use and is excluded from final model fitting.

| Nominal development ratio | Random and price-stratified train / evaluation | Calendar cutoff train / evaluation | Recent training budget / common 2022 evaluation |
|---|---:|---:|---:|
| 70/30 | 35,634 / 15,272 | 34,487 / 15,380 | 35,660 / 22,393 |
| 80/20 | 40,724 / 10,182 | 39,906 / 10,291 | 40,759 / 22,393 |
| 90/10 | 45,815 / 5,091 | 45,424 / 5,103 | 45,884 / 22,393 |

The random, stratified and calendar-ratio candidates use the 2019–2021 pool only. Random experiments can mix future dates and repeat parcels. The price-stratified 80/20 split reduced price total-variation distance from 0.777 percentage points in the plain random split to 0.008, while year distance rose from 0.332 to 0.700 percentage points. The stratified 80/20 split still shared 882 parcels. This measures representation, and no predictive comparison ran. The primary 2022 comparison showed price-quintile total-variation distance of 12.87 percentage points. Quintile thresholds came from training prices and are diagnostic only.

Five GroupKFold runs kept entire borough-block groups together. Every evaluation fold contained about 10,181 records. Borough holdouts measured both same-period geography and future unseen geography. Future borough slices contained 243–8,940 validation rows. Manhattan is the smallest, so subgroup estimates may be unstable. NYC boroughs are spatial proxies. There is no cross-city external validation. The aggregate fold tables report years, boroughs, property types and development price segments. Calibration and final prices were excluded from all diagnostics.

## Repeat-sale and 2019 sensitivity

The known-property 2022 scenario evaluates 1,704 sales on 1,685 parcels that also have earlier training records. It uses 52,720 earlier training rows after restoring eligible prior sales on those parcels. It does not alter the primary holdout or admit a parcel reserved for calibration or final evaluation. The matching-date and earlier-sale checks remain in force. Repeat-allowed expanding folds are separate diagnostics on the same evaluation windows as their primary counterparts.

Phase 03 retained 9,515 of 23,510 historically matched 2019 rows (40.47%). PLUTO 18v1 retained 0 of 13,822, with 13,478 primarily flagged as missing or stale core provenance and 344 assigned other invalidity reasons. PLUTO 18v2.1 retained 9,515 of 9,688 (98.21%). No Q1 or Q2 rows survived. Q3 retained 56.98% and Q4 98.12%. Manhattan retained 29.03%, with only 63 cleaned records. The bottom price quintile retained 37.88% compared with 42.59% in the middle quintile. The source break concentrates 2019 in late-year transactions and changes geographical and price representation. The diagnostics do not prove a downstream performance effect.

Register the with-2019 primary training pool (50,906 rows) against the without-2019 pool (42,012) on the same 22,393 protected 2022 records. In Phase 05, hold preprocessing and the candidate estimator fixed and fit both only within their assigned training rows. Report temporal coverage, retained sample size and subgroup estimates. Add a matched-size development sensitivity if differences could reflect training size. The primary protocol retains eligible 2019 rows pending predictive evidence.

## Fold fitting and access contract

Use the checksum-verified development fold accessor for stable IDs. Fit cloned imputation, categorical vocabulary, scaling, feature selection, PCA and any supervised target transformations on the same permitted training rows. Fit future Box–Cox lambda and target transform parameters on training labels only. Transform validation using that fitted state. The Phase 03 roster is a frozen, development-audited eligibility contract. Phase 04 introduced no fitted modelling transform. A test gives validation a unique category and an extreme number and shows that neither changes the fitted vocabulary or scaler. The unseen category falls back cleanly.

Price-derived reference features require an explicit allowed training-ID set, a verified publication timestamp and a sale date strictly earlier than the prediction date. Exclude same-day, own-transaction and protected parcel records. Unknown availability is ineligible. Tests replace inaccessible prices with extreme values and verify the allowed reference result stays invariant. The 2024 labels remain reserved for Phase 12 evaluation. Phase 04 opened neither protected target store. Earlier operational eligibility access and same-account filesystem limitations remain documented. No prediction metrics or model fitting ran in this phase.

## Reproduction

The three private Parquet manifests verify byte for byte across two independent builds. They record the frozen dataset and configuration hashes, role, date, parcel hash, geography, assignments and purge reasons. A checksum edit is rejected before payload open.

```powershell
.venv/Scripts/python.exe -m src.cli split --split-dir data/splits/phase04/new_run
.venv/Scripts/python.exe -m src.cli validate-splits --split-dir data/splits/phase04/verified --repeat data/splits/phase04/new_run
.venv/Scripts/python.exe -m src.cli eda --partition development --split-dir data/splits/phase04/verified
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider
```

- [Role distributions](phase04/role_distributions.csv)
- [Fold counts](phase04/fold_counts.csv) and [fold distributions](phase04/fold_distributions.csv)
- [Distribution shifts](phase04/fold_distribution_shift.csv)
- [2019 segment retention](phase04/retention_2019_segments.csv) and [primary reasons](phase04/retention_2019_reasons.csv)
- [Coverage figure](phase04/split_and_retention.png)
- [Deterministic verification](phase04/deterministic_verification.json)
