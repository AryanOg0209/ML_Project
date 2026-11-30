# Predicting Real Estate Prices — CasaCast

<p class="authors"><b>Problem ID:</b> PID 7 (Real Estate Price Prediction) &nbsp;|&nbsp; <b>Team:</b> Nexus<br><b>GitHub:</b> <a href="https://github.com/AryanOg0209/ML_Project">https://github.com/AryanOg0209/ML_Project</a></p>

<p class="authors"><b>Submitted by:</b><br>Hemant Jagnani — BT2024226 &nbsp;|&nbsp; Surya Karthik — BT2024230<br>Aryan Malik — BT2024006 &nbsp;|&nbsp; Aangir Doshi — BT2024078</p>

## Abstract

This project estimates historical sale prices of one- to three-family homes in New York City (NYC) and flags recorded or asking prices that differ sharply from the estimate. We combined city sales with dated property and Census records to build 106,270 cleaned transactions with 59 candidate features. Because both prices and public records change over time, we trained, tuned, calibrated and tested on successive periods, and kept each property within one active period. We compared nine model families, simple baselines and several ways of combining models. The final model combines Gradient Boosting, XGBoost, Random Forest and CatBoost. On 10,373 sales from 2024, evaluated only after the model and its intervals were fixed, it achieved an RMSLE of 0.4661, a mean absolute error of $263,626, a median absolute percentage error of 13.50% and an R² of 0.6098. Its nominal 80% intervals covered 77.72% of all test sales but only 49.44% of those above $2 million. The model improves on the baselines, but it does not provide reliable intervals for every group of homes.

## 1. Introduction

A useful valuation model must use only information that was available when a home was valued. This is difficult with public data. A current property register may describe changes made after a sale, assessed values may respond to market prices, and a past sale may not be published until weeks later. A model that uses such information can perform well in an experiment but could not have produced the same estimate at the time.

We treat the task as hedonic regression, in which a home's price is related to its physical features, location and timing [1]. The target is the recorded sale price in US dollars, without inflation adjustment. It is not an independent appraisal. The model estimates the price at the sale date using property information already published by then. It covers single-, two- and three-family homes in the five NYC boroughs. The application accepts valuation dates from January 2023 to December 2024. It does not estimate current prices or support other cities.

The project had four objectives: to build a dataset that meets the size and feature requirements without using future information; to compare the required models on the same data; to explain where and why they fail; and to provide a working application that shows uncertainty as well as an estimate. An observed price is compared with the estimate only after the prediction, so it cannot affect that prediction. A large difference calls for review. It does not prove that the home is overpriced or underpriced.

Root mean squared logarithmic error (RMSLE) is the main selection measure because it compares relative errors across a wide range of prices. No single measure is sufficient, so we also report mean absolute error (MAE), root mean squared error (RMSE), median absolute percentage error (MdAPE) and R², all calculated in dollars or from dollar predictions. MdAPE describes a typical percentage error, whereas RMSE gives more weight to large dollar errors. Bias is the estimate minus the recorded price, so a negative value means underestimation.

## 2. Dataset, Integration and Exploratory Analysis

### 2.1 Dataset selection and sources

Our first prototype used the Ames Housing data [2]. With 2,930 sales, it was far below the required 100,000 records, and the project brief does not allow it as the main dataset. We also considered England and Wales, but the price data had few property features and the matching energy certificates had access restrictions. NYC was a better choice because its sales and property records share the ten-digit Borough-Block-Lot (BBL) parcel number. All Ames work is kept separate and is not used in the results below.

NYC Department of Finance sales files [3] for 2019–2024 contain 499,775 records. We matched them to nine archived releases of the city's PLUTO land-use data [4]. For each sale, we used a release already public by that date, not the latest one. Tract-level features came from American Community Survey (ACS) five-year editions [5], also matched by publication date. Deed records from ACRIS [6] provided publication dates for comparable sales. We examined mortgage rates but did not use them because their full release history could not be verified. Distances to amenities and interior condition were not available in the final data. These government sources are public, and the project records their terms. Dates, missing fields and later corrections still limit their quality. Links are listed after the references.

### 2.2 Cleaning and final population

Restricting the data to one- to three-family homes left 229,355 records. We removed 99,334 records below $10,000 because many appeared to be nominal transfers. This rule does not prove that a sale was at arm's length, and it uses the sale price itself. It was applied to every year, including 16,809 records from 2024. The results therefore apply only to sales of at least $10,000. We checked for duplicates, unmatched parcels and invalid areas, unit counts, construction years and zoning codes. We did not remove expensive homes simply for being expensive. The final 59 features comprise 26 PLUTO, 29 ACS, 3 engineered and 1 calendar feature. Areas are in square feet, lengths in feet and coordinates in degrees. Among the other features, 22 are shares and 9 are categories. No random sampling was used; all eligible records were kept.

<p class="caption"><b>Table 1.</b> Cleaned sales and the active data after separating repeated properties.</p>

| Role | Sale years | Cleaned | Purged | Active |
| --- | ---: | ---: | ---: | ---: |
| Training | 2019–2021 | 54,267 | 3,361 | 50,906 |
| Validation | 2022 | 23,668 | 1,275 | 22,393 |
| Calibration | 2023 | 17,962 | 585 | 17,377 |
| Final test | 2024 | 10,373 | 0 | 10,373 |
| Total | 2019–2024 | 106,270 | 5,221 | 101,049 |

A property sold in more than one period could reveal its earlier price to a later test. We therefore removed 5,221 earlier records whose parcel appeared in a later period. This left 101,049 active records, while all 106,270 cleaned records remain documented. Repeat sales within the same period were kept.

Data retention was uneven. After the eligibility, duplicate and match checks, the final cleaning stage kept 40.5% of 2019 sales and 55.1% of 2024 sales, compared with 98.5%–99.2% in other years. Missing or outdated core property data removed 13,478 records from 2019 and 8,156 from 2024. We did not relax the rule to gain records, but selection bias cannot be ruled out. Cleaned sales numbered 9,515 in 2019, 18,492 in 2020, 26,260 in 2021, 23,668 in 2022, 17,962 in 2023 and 10,373 in 2024. Only 122 test sales are from the third quarter of 2024.

### 2.3 Price distribution and market change

Prices from 2019–2022 were strongly right-skewed: the median was $760,000, the mean $967,033 and the maximum $87.4 million. Skewness fell from 21.63 in dollars to −0.61 after a log transformation and 0.12 after a Box-Cox transformation. The median rose from $680,000 in 2019 to $850,000 in 2022 (Figure 1). Models trained on earlier sales can therefore underestimate later prices. We did not adjust prices with an index because its release history would also need checking. Sale month is a feature, but it captures only seasonality, not long-term price growth. Across 2020–2022, December had the most cleaned sales (6,003) and April the fewest (4,559). This period includes the pandemic, so it may not show a normal seasonal pattern. Manhattan has few sales but by far the highest median price.

![](../source/figures/eda.png)

<p class="caption"><b>Figure 1.</b> Price distribution and market trend. Panels (a) and (c) use cleaned 2019–2022 sales; panel (b) uses candidate sales before the final data-freshness check. Prices are not adjusted for inflation.</p>

## 3. Preprocessing and Leakage Prevention

### 3.1 Missing values, encoding and feature engineering

Missingness was examined by feature, borough, property type, year and data release. A true zero, such as no commercial area, is different from an unknown value, so unknown values stayed missing until processing within each training fold. With a log target, median and mean imputation performed almost the same: CatBoost scored 0.3975 and 0.3974, Ridge 0.4230 and 0.4229, and the Decision Tree 0.4374 and 0.4371. We chose the median because it is less affected by skewed values, not because it was more accurate. Group-median imputation was also tested with Ridge and made almost no difference. Missing-value indicators had little effect overall. KNN and iterative imputation were not run.

Category codes such as zoning have no natural order. We used one-hot encoding, grouped categories with fewer than ten training records and ignored unseen categories. Frequency encoding increased Ridge RMSLE to 0.4292. A zoning price feature based only on published past sales also performed worse than one-hot encoding. Numeric features were scaled for the shared model pipeline. Scaling is important for Ridge and PCA but is not needed for tree splits. The engineered features are building area per unit, land area per unit and building area per floor. Property age was left out because it nearly duplicated construction year. Price per square foot was excluded because it contains the target.

### 3.2 Target transformation, outliers and correlated features

We compared targets in dollars, logs and Box-Cox units [7]. Pooled CatBoost RMSLE was 0.4182, 0.3975 and 0.3962, respectively. For Ridge, the scores were 1.1566, 0.4230 and 0.4225. We chose Box-Cox, estimated its parameter from training prices only and converted predictions back to dollars before evaluation. This conversion does not generally produce the expected dollar price.

In the first fold, the variance inflation factors for lot and building area were 23.1 and 18.5, showing strong overlap among features. This makes linear coefficients unstable. Ridge reduces this problem, while trees may divide importance between related features. One source error had a severe effect: a lot frontage recorded as 9,170.17 feet, later corrected to 63 feet, led an uncapped Ridge model to predict $75.1 billion for a home sold for $975,000. We kept the value published at the time rather than applying a future correction. Instead, the final design treats frontage and depth as missing when their product is inconsistent with lot area.

### 3.3 Leakage audit and validation

Table 2 explains which feature groups were considered safe to use. Publication dates mattered as much as event dates. A sale may happen before a valuation but become public later, so comparable prices were used only after a conservative publication date based on ACRIS. Imputation, encoding, scaling, PCA and target transformations were fitted separately within each training fold.

<p class="caption"><b>Table 2.</b> Feature-group leakage audit for valuation at the sale date.</p>

| Feature group | Decision | Reason |
|:---|:---|:---|
| Building, lot and zoning (PLUTO) | Safe with dates | Release was published by the valuation date; old core data was excluded |
| Location | Safe with dates | Coordinates came from dated parcel data; none were invented |
| Census tract features (ACS) | Safe with dates | Edition was published by the valuation date; not used in the final model |
| Sale month and area ratios | Safe | Known at valuation and calculated without the price |
| Past comparable prices | Baseline or display only | Published before valuation; the same parcel was excluded |
| Price, price per area, assessed or automated values | Excluded | Contain the target or may be affected by market prices |
| Mortgage rates | Excluded | Full release history was not verified |
| Transaction, parcel and release identifiers | Excluded as inputs | Used only for matching, grouping and checks |

Training used 2019–2021, with five expanding time windows for tuning. We used 2022 for validation, 2023 for interval calibration and 2024 for the final test. Parcels from later periods were removed from earlier periods. Random splits do not test performance on future homes because they mix years and may include the same parcel on both sides. LightGBM RMSLE was 0.397–0.407 on random 2019–2021 splits, 0.385–0.411 on other chronological splits within the same years and 0.442 on 2022. These tests contain different sales. They do not prove that random splitting alone caused the lower error. Chronological validation was chosen because it matches the intended use, while the weaker 2022 result shows that performance can change over time.

## 4. Model Methodology

### 4.1 Baselines and required models

We used global mean and median prices, a neighbourhood median based on past sales, comparable sales, ordinary least squares (OLS) on core features, and Ridge regression [8]. The neighbourhood baseline matters most: a complex model that cannot beat nearby past prices has little value for this task.

A **Decision Tree** divides homes using simple rules and can capture interactions, but its predictions change in steps. **Random Forest** [9] averages many decorrelated trees to reduce variance. Boosting builds trees in sequence. **AdaBoost** for regression [10] gives more weight to cases with large errors. **Gradient Boosting** [11] adds trees that reduce a chosen loss; the selected model used absolute error, which limits the effect of extreme values. **XGBoost** [12] adds regularisation and uses second-order gradients. **LightGBM** [13] uses histogram-based, leaf-wise tree growth for efficiency. **CatBoost** [14] uses ordered methods designed to reduce prediction shift. The shared benchmark used one-hot categories for every model. A separate test of CatBoost's native categorical method did not improve its accuracy.

### 4.2 Training and tuning

All nine models used the same 59 source features, target and data splits. We tested 15 settings per model in each of five time windows, for 675 fits. Settings were chosen by RMSLE on 34,201 out-of-fold (OOF) predictions, where each prediction was made for a later window not used to train that model. The selected settings were then refitted on 2019–2021 and tested on 22,393 sales from 2022. The equal trial budget makes the comparison consistent, but it does not guarantee the best possible settings for each model.

### 4.3 Principal component analysis

PCA was tested because the encoded features are numerous and correlated. Standardisation and PCA were fitted separately on each training fold. Across folds, 33–34, 48–49 and 76–78 components explained 90%, 95% and 99% of the variance, respectively.

<p class="caption"><b>Table 3.</b> Effect of PCA on pooled OOF RMSLE. Lower is better.</p>

| Model | No PCA | 99% variance | 95% variance | 90% variance |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 0.4225 | 0.4289 | 0.4318 | 0.4368 |
| LightGBM | 0.3979 | 0.4178 | 0.4174 | 0.4188 |
| Decision Tree | 0.4316 | 0.4675 | 0.4659 | 0.4656 |

PCA increased the error in every comparison in Table 3. The components with the most feature variance are not necessarily those most useful for predicting price. They also mix features such as location, size and zoning, making it harder for trees to use simple split points. PCA with 99% variance was kept as a required benchmark, but not in the final model. This result applies to these features and settings, not to PCA in general.

## 5. Model Benchmark and Final Model Selection

### 5.1 Comparison of individual models

<p class="caption"><b>Table 4.</b> Development results. Columns after OOF RMSLE show 2022 results; lower is better except for R².</p>

| Model | OOF RMSLE | 2022 RMSLE | MAE | RMSE | MdAPE | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | 0.3939 | 0.4354 | $247k | $752k | 14.0% | 0.641 |
| XGBoost | 0.3970 | 0.4420 | $268k | $769k | 17.0% | 0.624 |
| LightGBM | 0.3979 | 0.4421 | $270k | $795k | 17.1% | 0.599 |
| Random Forest | 0.3990 | 0.4412 | $266k | $753k | 16.9% | 0.639 |
| CatBoost | 0.3991 | 0.4428 | $270k | $788k | 17.1% | 0.605 |
| Ridge | 0.4225 | 0.4666 | $301k | $965k | 18.7% | 0.408 |
| PCA + Ridge | 0.4289 | 0.4718 | $305k | $979k | 19.1% | 0.391 |
| Decision Tree | 0.4316 | 0.4688 | $303k | $885k | 19.1% | 0.502 |
| AdaBoost | 0.4714 | 0.5139 | $366k | $894k | 26.0% | 0.492 |
| Comparable sales | 0.4302 | 0.4621 | $278k | $784k | 16.8% | 0.610 |
| Neighbourhood median | 0.4429 | 0.4780 | $304k | $882k | 17.8% | 0.505 |
| Global median | 0.5991 | 0.6372 | $464k | $1,298k | 25.6% | −0.070 |
| Global mean | 0.6010 | 0.6204 | $460k | $1,262k | 31.7% | −0.011 |
| OLS (core features) | 0.8108 | 0.8836 | $421k | $974k | 29.9% | 0.397 |

Gradient Boosting had the lowest OOF RMSLE (0.3939) and the lowest 2022 RMSLE of any single model (0.4354). In 2022, the five strongest tree ensembles also beat the comparable-sales baseline (0.4621), but Ridge, PCA with Ridge, the Decision Tree and AdaBoost did not. A complex method is therefore not automatically better than a well-designed local comparison. Random Forest had a much lower error on its training data than on later data, which suggests overfitting. AdaBoost underestimated many prices, but it did better than Gradient Boosting in the lowest price group. The best overall model is not best for every group.

### 5.2 Combining models

Averaging models helps when their errors are not identical. For a weighted average, error variance depends on each model's variance and the covariance between their errors. The correlation between XGBoost and LightGBM log errors was 0.984, so combining them adds little diversity. Gradient Boosting's error correlation was 0.920 with Ridge and 0.906 with AdaBoost, but those models were less accurate. Both accuracy and diversity are needed.

We compared 511 equal-weight subsets on both dollar and log scales, as well as constrained weights and stacking [15]. Each stack learned how to combine predictions using only predictions from earlier time windows. Nested OOF scores cover windows 2–5 and 24,608 sales, so they should not be compared directly with the five-window scores in Table 4. Huber regression was tested because it reduces the influence of very large residuals. Table 5 compares the main choices.

The first stack selected used five models and all 59 features. Later analysis led to three changes. Removing ACS features reduced nested RMSLE from 0.3778 to 0.3767. LightGBM's weight was close to zero and changed sign between samples because the base predictions were highly correlated, with variance inflation factors of 23.4–55.3 (53.0 for LightGBM). Removing it gave 0.3766. Treating inconsistent lot dimensions as missing gave 0.3764. The differences after removing ACS are small and do not show that each change is important on its own. Weighting recent sales more heavily gave 0.3767 and was not chosen. A fixed rule ranked candidates by nested OOF RMSLE and favoured fewer models when scores were within 0.001. Table 5 does not prove that the final choice is globally optimal. The candidates were chosen using earlier findings, including results from 2022, and the tuning windows had already been used.

<p class="caption"><b>Table 5.</b> Selected combinations. The 2022 results informed development and are not independent evidence for the final model.</p>

| Combination | Nested OOF RMSLE | 2022 RMSLE | 2022 MAE | 2022 R² |
| --- | ---: | ---: | ---: | ---: |
| Final four-model stack | 0.3764 | 0.4303 | $230k | 0.707 |
| Huber stack, five models | 0.3778 | 0.4319 | $231k | 0.681 |
| Huber stack, all nine | 0.3770 | 0.4320 | $231k | 0.664 |
| Ridge stack, five models | 0.3790 | 0.4321 | $243k | 0.666 |
| Constrained weights, five models | 0.3795 | 0.4337 | $251k | 0.642 |
| Huber stack, four boosters | 0.3789 | 0.4340 | $234k | 0.668 |
| Equal weights, five models | 0.3812 | 0.4363 | $259k | 0.628 |
| Gradient Boosting alone | 0.3813 | 0.4354 | $247k | 0.641 |

The final model uses 30 features and was trained on 73,299 sales from 2019–2022. Let <i>p</i><sub>j</sub> be the price predicted by model <i>j</i>. The combined estimate is calculated as follows and limited to the supported price range:

<p class="equation">log(1 + <i>ŷ</i>) = −0.298 + 0.534 log(1 + <i>p</i><sub>GB</sub>) + 0.054 log(1 + <i>p</i><sub>XGB</sub>) + 0.400 log(1 + <i>p</i><sub>RF</sub>) + 0.041 log(1 + <i>p</i><sub>CB</sub>)</p>

Most of the weight goes to Gradient Boosting and Random Forest, two accurate models with different learning methods. The weights are not measures of causal importance. When only basic details are available, the application uses a separate Gradient Boosting model trained for that purpose.

## 6. Additional Analysis: Features and Visualisation

### 6.1 Feature ablation and selection

In the ablation study, we removed one feature group, refitted each model and measured the change in 2022 RMSLE. Features calculated from a removed group were also removed. Figure 2 shows three contrasting models. The full results cover all nine models, although not every model was tested with every group.

![](../source/figures/ablation.png)

<p class="caption"><b>Figure 2.</b> Feature results on 2022 sales. In panel (a), a bar above zero means that removing the group increased error.</p>

Size was important for Gradient Boosting: removing it changed RMSLE by +0.0153. Removing coordinates changed RMSLE by +0.0109, and removing both coordinates and ACS features by +0.0432. This is much larger than the effect of removing ACS alone (+0.0006), which suggests that coordinates and neighbourhood data contain similar information. Ridge cannot easily learn complex location patterns from coordinates and depended more on ACS features; its error changed by +0.0344 without them. Removing the three area ratios changed Gradient Boosting RMSLE by +0.0011, so they offered a small benefit. These results agree with property valuation theory: size and location matter, but the way a model uses them depends on its form.

More features did not always help. Removing ACS data changed the five-model stack's RMSLE by −0.0014. Median tract rent shifted between 2019 and 2022, with a population stability index of 0.335. A plausible explanation is that neighbourhood values became outdated while coordinates already captured much of the location pattern. The experiment shows better prediction without ACS data, but it does not prove this explanation or show that neighbourhoods do not matter.

Mutual information was calculated only from training data. Ten features produced RMSLE scores of 0.4492 for LightGBM and 0.4397 for Gradient Boosting. With 50 features, the scores were 0.4416 and 0.4354, compared with 0.4421 and 0.4354 with all 59. A smaller set can therefore perform almost as well, but mutual information scores each feature separately and can miss useful combinations. The effects of PCA are shown in Table 3.

### 6.2 Data and prediction visualisation

Figure 1 shows why the target needed transformation and why time matters. Figure 3 compares actual and predicted prices in the 2024 test. Most homes lie close to the diagonal, but estimates for unusually low recorded prices are too high, while estimates for many expensive homes are too low. A single overall score would hide this pattern. The typical error also became more negative late in the year. Changes in the mix of eligible homes may have contributed, so this is not evidence of a market trend by itself. The application also provides a borough price map and quarterly trends.

<div class="pair">

![](../source/figures/observed_predicted.png)

![](../source/figures/quarterly.png)

</div>

<p class="caption"><b>Figure 3.</b> Original 2024 results in greyscale. Left: actual and predicted prices; shade shows the number of sales. Right: median estimate minus sale price by quarter.</p>

## 7. Additional Analysis: Robustness, Errors and Efficiency

### 7.1 Robustness and distribution shift

We changed the 2022 inputs without retraining the models. With 30% of values randomly missing, RMSLE changed by +0.0552 for the five-model stack, +0.0612 for Gradient Boosting, +0.0753 for CatBoost and +0.0589 for Ridge. With 20% numeric noise, the changes were +0.0304, +0.0319, +0.0316 and +2.1015, respectively. Ridge RMSLE reached 2.568. Small changes on its transformed scale can become very large in dollars (Figure 4). When building area was missing, the stack's RMSLE changed by +0.0376. Hiding ACS data from the trained stack changed it by +0.0660. This does not contradict the ablation result: a model trained to use a feature may fail when it disappears, while a model trained without it can learn another pattern.

LightGBM's mean RMSLE was 0.413 on held-out blocks, but 0.652 when a whole borough was held out. For unseen boroughs in 2022, it was 0.894 in Manhattan and 0.740 in Brooklyn. The model works much better near areas it has seen, so it cannot be assumed to work in another city. Gradient Boosting improved from 0.4519 with 3,000 training sales to 0.4354 with all training sales. However, training on only the newest 25% of sales improved LightGBM from 0.4421 to 0.4398 and Ridge from 0.4666 to 0.4615. More data can help, but older data may no longer reflect the market.

![](../source/figures/robustness.png)

<p class="caption"><b>Figure 4.</b> Effect of missing values and numeric noise on 2022 RMSLE. Panel (b) uses a log scale. The stack is the earlier five-model version.</p>

### 7.2 Error analysis

Table 6 reports the final model's 2024 errors. Actual price groups are used only for diagnosis, since the actual price would not be known at prediction time. RMSLE was 3.15 for the lowest-priced 1% and 0.78 for the highest-priced 1%; MdAPE for the latter was 26.8%. Very low recorded prices may be unusual transfers, but the data cannot confirm this. For luxury homes, missing condition details, few similar sales and tree averaging are plausible causes of underestimation. They were not tested separately.

The weaknesses also differ by model. For 2024 sales above $2 million, RMSLE was 0.503 for the five-model stack, 0.507 for the four-booster stack, 0.513 for the final model, 0.553 for Gradient Boosting and 0.864 for AdaBoost. The final model was therefore not the best for luxury homes. For sales at or below $25,000, every model had a very high error: RMSLE was 3.769 for AdaBoost, 3.872 for comparable sales and 3.961 for the final model. The data does not identify distressed sales, so these groups cannot be used to measure distressed-sale accuracy.

<p class="caption"><b>Table 6.</b> Final-model errors and nominal 80% interval coverage in 2024. Limited coverage is for the limited-input model.</p>

| 2024 group | Sales | RMSLE | MAE | Median bias | Full coverage | Limited coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bronx | 1,114 | 0.416 | $168k | −$24k | 77.8% | 76.9% |
| Brooklyn | 2,948 | 0.540 | $409k | $1k | 70.3% | 69.8% |
| Manhattan | 116 | 0.588 | $2,775k | $154k | 56.0% | 48.3% |
| Queens | 4,257 | 0.470 | $182k | −$4k | 80.0% | 79.1% |
| Staten Island | 1,938 | 0.337 | $127k | −$34k | 85.2% | 83.0% |
| Up to $25,000 | 34 | 3.961 | $873k | $716k | 0.0% | 0.0% |
| Above $2 million | 621 | 0.513 | $1,497k | −$676k | 49.4% | 38.0% |

Queens and Staten Island had the highest coverage, while Brooklyn and especially Manhattan had lower coverage. Manhattan has only 116 test sales, so its results are uncertain. Full-input coverage also differed by property type: 80.94% for single-family, 74.59% for two-family and 73.08% for three-family homes. These differences may reflect borough, price and property mix rather than the group itself.

### 7.3 Efficiency and interpretability

Table 7 compares development costs. LightGBM trained fastest among the boosting models, while Gradient Boosting was the most accurate single model. Replacing the five-model stack with four boosters reduced its size by 93.8% and increased RMSLE by 0.0020. These costs are for the development models, not the final model. The choice depends on whether accuracy, speed or storage matters most.

<p class="caption"><b>Table 7.</b> Development computing costs, measured on one Windows computer with two threads. Prediction is the median per home.</p>

| Model | Training (s) | Prediction (ms) | Size (MB) | 2022 RMSLE |
| --- | ---: | ---: | ---: | ---: |
| Five-model stack | 95.54 | 68.2 | 8.61 | 0.4319 |
| Four-booster stack | 79.25 | 41.6 | 0.53 | 0.4340 |
| Gradient Boosting | 73.05 | 9.3 | 0.15 | 0.4354 |
| XGBoost | 1.31 | 10.1 | 0.16 | 0.4420 |
| LightGBM | 0.71 | 9.3 | 0.11 | 0.4421 |
| Random Forest | 16.29 | 26.9 | 8.05 | 0.4412 |
| CatBoost | 4.17 | 14.8 | 0.10 | 0.4428 |
| Ridge | 0.56 | 9.6 | 0.006 | 0.4666 |
| PCA + Ridge | 0.10 | 10.3 | 0.11 | 0.4718 |
| Decision Tree | 1.54 | 8.1 | 0.023 | 0.4688 |
| AdaBoost | 53.06 | 16.2 | 0.10 | 0.5139 |

Feature importance was measured by shuffling feature groups in the earlier five-model stack. The resulting increases in RMSLE were 0.093 for size, 0.076 for ACS data and 0.052 for coordinates. We also checked SHAP values [16] and how predictions changed with building area, land area, age and location. As building area increased from 992 to 3,621 square feet, the partial-dependence estimate for the median price rose from $672,262 to $1,096,828. This agrees with the expected value of extra space, although the effects of location and age were not simple straight lines. These results describe patterns learned by an earlier model. They do not show cause and effect or explain individual predictions from the final model. Together, the feature, visualisation, efficiency, robustness, error and interpretability studies address all six optional analyses; at least three were required.

## 8. Final Evaluation, Uncertainty and Application

### 8.1 Final 2024 test

The model, interval method and test procedure were fixed before the 2024 evaluation. Predictions for all 19 methods were saved before they were compared with the 2024 sale prices. Table 8 shows 18 of these methods; the omitted method is an earlier version of Ridge.

The final model had the lowest observed RMSLE and MAE of all 19 methods. Its RMSE was $920,379, its R² was 0.6098 and its mean bias was −$27,125. Compared with comparable sales, it reduced RMSLE from 0.4901 to 0.4661 and MAE from $313,693 to $263,626. Using a paired calendar-week bootstrap, the RMSLE difference was −0.0240 (95% interval −0.0303 to −0.0181) against comparable sales and −0.0068 (95% interval −0.0090 to −0.0045) against Gradient Boosting. Against the limited-input model (0.4680), it was −0.0019 (95% interval −0.0044 to +0.0005). Because this interval includes zero, the test does not show a clear RMSLE advantage for the full model over the limited one. The full model did have a lower MAE ($263,626 compared with $288,443). The intervals were not adjusted for multiple comparisons. The final model's MAPE was 57.0%, much higher than its MdAPE, because percentage errors can be extremely large for very low sale prices.

<p class="caption"><b>Table 8.</b> Final test on the same 10,373 sales from 2024. Bias is estimate minus sale price.</p>

| Model | RMSLE | MAE | RMSE | MdAPE | R² | Mean bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final ensemble | 0.4661 | $264k | $920k | 13.5% | 0.610 | −$27k |
| Limited-input GBM | 0.4680 | $288k | $987k | 16.7% | 0.551 | −$119k |
| Five-model stack | 0.4756 | $271k | $944k | 13.8% | 0.589 | $2k |
| Four-booster stack | 0.4792 | $276k | $964k | 14.1% | 0.572 | $10k |
| Random Forest | 0.4683 | $289k | $967k | 17.5% | 0.570 | −$132k |
| CatBoost | 0.4691 | $288k | $1,030k | 16.6% | 0.511 | −$93k |
| XGBoost | 0.4693 | $288k | $1,003k | 16.8% | 0.537 | −$116k |
| LightGBM | 0.4702 | $289k | $992k | 17.1% | 0.547 | −$110k |
| Gradient Boosting | 0.4728 | $282k | $996k | 14.9% | 0.543 | −$51k |
| Ridge | 0.4951 | $321k | $1,103k | 18.3% | 0.440 | −$47k |
| PCA + Ridge | 0.5040 | $330k | $1,082k | 19.1% | 0.461 | −$40k |
| Decision Tree | 0.5041 | $338k | $1,083k | 20.5% | 0.460 | −$133k |
| AdaBoost | 0.5293 | $380k | $1,129k | 25.5% | 0.413 | −$270k |
| Comparable sales | 0.4901 | $314k | $1,021k | 19.3% | 0.520 | −$120k |
| Neighbourhood median | 0.5058 | $343k | $1,121k | 20.2% | 0.421 | −$141k |
| Global median | 0.6478 | $478k | $1,505k | 27.8% | −0.044 | −$308k |
| Global mean | 0.6522 | $490k | $1,477k | 33.4% | −0.005 | −$101k |
| OLS (core features) | 0.9364 | $462k | $1,239k | 31.8% | 0.293 | −$75k |

The same final design had a 2022 development RMSLE of 0.4303, compared with 0.4661 in 2024. These figures use different homes and training periods, so the change cannot be explained by market movement alone.

### 8.2 Prediction intervals

Intervals were built using split conformal calibration [17] on 17,377 sales from 2023 that were not used to train the model. On the log scale, the interval is the estimate plus or minus 0.299 for the full model and 0.312 for the limited one. Both values come from the absolute errors on the 2023 sales. If calibration and future sales were exchangeable, this method would support 80% coverage on average. Sales from different years may not be, and the method makes no such promise for each borough, price group or home.

In 2024, full- and limited-input intervals covered 77.72% and 76.63% of sales, respectively. Full-input coverage fell to 70.32% in Brooklyn and 56.03% in Manhattan. It was 49.44% for 621 sales above $2 million; 285 of the 314 misses were above the interval, and the median error was −$675,694. None of the 34 sales at or below $25,000 was covered (0 of 34), with a median overestimate of $716,047. One global error width cannot correct estimates that are consistently too high or low for a group, and it may not suit groups whose errors vary differently. Borough intervals were also tested, but Manhattan had only 174 calibration sales, fewer than the required 300. We did not change the intervals after seeing the 2024 results. A revised method would need new test data.

Without the application's warning rules, the full-input test placed 791 prices above and 1,520 below their intervals. All 2024 comparisons carry a date warning and need review, so the application does not label these homes as overpriced or underpriced. There are no independent appraisals with which to measure how accurately unusual prices are detected.

### 8.3 Application

The working web application uses the saved final models through a FastAPI service; a Streamlit interface uses the same prediction code. Users can enter basic or detailed property information and see an estimate, price range and warnings. If location and BBL are provided, it searches for similar sales published before the valuation date. It can also compare an entered price without changing the estimate, show past sales and a borough map, compare model results, test what-if changes and process up to 100 homes from a CSV file. Dates outside 2023–2024, unsupported property types and invalid values are rejected. Comparable-sales data excludes Staten Island and includes sales only up to December 2021, so there are fewer matches for later dates. The app runs locally; the repository contains the code, and its data must be restored separately.

![](../source/figures/app.png)

<p class="caption"><b>Figure 5.</b> Estimate page in the CasaCast application, shown in greyscale.</p>

## 9. Discussion, Limitations and Conclusion

The main result is not simply that an ensemble had the lowest error. Dated records, simple baselines and tests on later sales made the results more credible. Tree ensembles captured local price patterns that linear models could not represent easily. Combining accurate models with different errors helped, but the gain over the best single model was modest. PCA did not improve the results. Removing ACS features helped the stack, even though they were useful to Ridge and when tested alone. A feature's value therefore depends on the model, the other features and the period.

These findings have limits. The dataset covers one city and excludes sales below $10,000, interior condition, verified details of unusual transactions and independent appraisals. Uneven retention in 2019 and 2024 may have introduced selection bias. Renumbered parcels may not all be linked, and the source data still contains errors. The development results guided several choices and are not a substitute for the final test. That test covers a single year, with few sales in some groups. The models do not show what causes prices to change, and the intervals are not reliable for every type of home. CasaCast is an academic tool for past valuation dates. It does not replace a professional appraisal.

In conclusion, CasaCast met the dataset, modelling, analysis and application requirements while limiting the use of future information. On the 2024 test sales, the final ensemble had the lowest RMSLE and MAE of the methods tested. The results also identify where its estimates should not be relied on, especially for luxury homes, very low recorded prices and groups with few sales. Future work should add better information on property condition and transactions, preserve more frequent property snapshots, and test time- or price-based calibration using only information known at prediction time. Any updated model should be tested on a new period that has not been used for development.

## References

<div class="refs">

1. S. Rosen, "Hedonic prices and implicit markets," *Journal of Political Economy*, 82(1), 34–55, 1974.
2. D. De Cock, "Ames, Iowa: Alternative to the Boston Housing data," *Journal of Statistics Education*, 19(3), 2011.
3. NYC Department of Finance, *Annualized Sales Data*, 2019–2024. nyc.gov/finance.
4. NYC Department of City Planning, *Primary Land Use Tax Lot Output (PLUTO)*, archived releases.
5. U.S. Census Bureau, *American Community Survey 5-Year Estimates*, 2017–2021 editions.
6. NYC Department of Finance, *ACRIS Real Property Master and Legals*. NYC Open Data, bnx9-e6tj and 8h5j-fqxa.
7. G. Box and D. Cox, "An analysis of transformations," *Journal of the Royal Statistical Society B*, 26(2), 211–252, 1964.
8. A. Hoerl and R. Kennard, "Ridge regression," *Technometrics*, 12(1), 55–67, 1970.
9. L. Breiman, "Random forests," *Machine Learning*, 45, 5–32, 2001.
10. H. Drucker, "Improving regressors using boosting techniques," *ICML*, 107–115, 1997.
11. J. Friedman, "Greedy function approximation: A gradient boosting machine," *Annals of Statistics*, 29(5), 1189–1232, 2001.
12. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," *KDD*, 785–794, 2016.
13. G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," *NeurIPS*, 30, 2017.
14. L. Prokhorenkova et al., "CatBoost: Unbiased boosting with categorical features," *NeurIPS*, 31, 2018.
15. D. Wolpert, "Stacked generalization," *Neural Networks*, 5(2), 241–259, 1992.
16. S. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 30, 2017.
17. J. Lei et al., "Distribution-free predictive inference for regression," *Journal of the American Statistical Association*, 113(523), 1094–1111, 2018.

</div>

## Project and Data Links

<div class="refs">

- **Project code:** <https://github.com/AryanOg0209/ML_Project>
- **NYC property sales:** <https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page>
- **NYC PLUTO:** <https://data.cityofnewyork.us/d/64uk-42ks>
- **ACRIS Master and Legals:** <https://data.cityofnewyork.us/d/bnx9-e6tj> and <https://data.cityofnewyork.us/d/8h5j-fqxa>
- **American Community Survey:** <https://www.census.gov/programs-surveys/acs>

</div>
