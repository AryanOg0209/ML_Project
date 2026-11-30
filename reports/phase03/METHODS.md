# NYC Phase 03 methods

## Cohort and data quality

The original input is NYC DOF annualized sales. Phase 02B assigns immutable source-row identities from standardized file and row positions, then flags repeated BBL-date-price tuples as possible duplicate representations. Different sale dates survive. Deed-level evidence to distinguish correction, partial conveyance and transfers spanning multiple lots is unavailable. Treat the screened rows as candidate market sales. The $10,000 heuristic does not establish arm’s-length status. High amounts alone are not grounds for removing a record. Neither distress nor genuine non-market status can be inferred from price alone. Track the parcel identifier in audit inputs for repeat-sale evaluation.

Effective PLUTO and native ACS vintages must be public by the New York valuation cutoff. Ages are calculated from development-observable dates. Phase 03 retains the previously frozen dynamic core policy, including the 730-day source-group check embedded in Phase 02B. Parcel geometry and construction year have separate source semantics. Missing ACS values and nonessential property measurements propagate as null.

The configuration requires finite positive core areas, a plausible integral construction year no later than valuation, one to three residential units, and recognizable building and zoning code syntax. A broad 1600 floor distinguishes real construction years from padding or implausible values. Scope or unit disagreements that still meet the primary cohort definition are flagged for review. Coordinate pairs outside the broad NYC validation bounds and alterations that imply a date before construction are masked. Positive extremes receive diagnostics only. No winsorization, learned imputation, encoding, scaling, outlier deletion by quantile, or fitted transforms enter the modelling artifacts.

## Leakage and later experiments

Model inputs use the explicit roster derived on development, excluding target, time provenance, transaction and parcel identifiers, contemporaneous price ratios, assessed or automated values, and any post-sale observations. Tract-level Census data describe an area and may encode socioeconomic proxies. Evaluate coverage and performance disparities later. Lagged local market features, comparable-sale aggregates and target encoding require fold-local, earlier-only reference records. Macro features remain excluded pending full release-vintage evidence.

Compare raw, log1p and Box–Cox targets out of fold in Phase 05. Raw squared error penalizes squared differences in USD. Squared log error penalizes differences on the log scale and corresponds to squared log ratios after the log1p shift. It differs from percentage error. A symmetric target histogram does not establish homoscedastic residuals or superior predictive performance.

For missing inputs compare median, training-fold group median, KNN, iterative imputation and native missing-value handling. Compare missing indicators and report missingness by source, borough, vintage and transaction segment. Compare one-hot, training-fold frequency and past-only target encoding with native categorical estimators. Ordinal encoding requires a documented order. Release-specific zoning vocabulary and rare levels need an explicit unseen-category policy.

Use IQR and MAD for diagnostics and compare robust losses to squared-error baselines later with valid extremes retained. Correlated inputs can inflate variance and destabilize coefficients in linear models. Trees can swap correlated split variables and spread importance across them. Feature selection and PCA require later controlled validation. No model was fit in Phase 03.
