# Phase 11 historical comparable sales

The frozen index contains 36,717 strict development sales with documented ACRIS publication evidence and usable spatial data. Its provenance is Phase 05 exact reference. The Phase 06 benchmark is kept separately for same-cohort point estimate comparisons, including its historical fallback policy.

Candidate sales must be observable before the requested date and no more than 1,095 days old. The search excludes the same transaction and parcel, matches borough and property type, uses a 1.2 km radius, limits comparable building area to half or twice the subject area, and limits known construction-year differences. It ranks the remaining sales with geographic distance and robust training-reference scales for log-area and construction-year differences. Up to 15 references are returned if at least five are found. Both distance scores were tested on the same deterministic development sample in the chronological folds. Error metrics below apply only to supported queries.

| Distance | Sample | Supported | Pooled RMSLE | MAE |
|---|---:|---:|---:|---:|
| euclidean | 2,140 | 1,619 | 0.4617 | $249,597 |
| manhattan | 2,140 | 1,619 | 0.4585 | $245,936 |

The locked method is **manhattan**. Disclosed references include sale date, prior availability date, price, area and similarity distance. They omit parcel identifier, address and raw ACRIS document ID. There is an explicit no-result state. Support varies by borough and date. ACRIS evidence in this recovery is from the four covered boroughs and the recorded pre-2022 reference window. It does not establish that an unusual sale or a directly neighboring property is economically comparable. [Fold-level results](phase11/comparable_distances.csv)
