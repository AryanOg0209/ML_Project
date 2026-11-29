# Imputation comparison

## Why it matters here
- Two kinds of missingness need different handling. **Structural** gaps (unit floor area for co-ops and condos, previous sale for first-time sales) are not imputed as if they were known. A missing-indicator flag lets the model learn "not recorded" as information. **Incidental** gaps (a lot missing from PLUTO fields, a tract with suppressed ACS values) are filled.
- Every imputer is fit on training data only, inside the pipeline.
## Reconstruction (hide 20% of known values, then impute)
| Method | mean normalised MAE |
|---|---|
| KNN (k=10) | 0.218 |
| Group median (nbhd x type) | 0.255 |
| Iterative (MICE) | 0.341 |
| Median | 0.568 |

## Downstream model accuracy (validation 2023)
| Method | Ridge | LightGBM |
|---|---|---|
| Median | 0.3952 | 0.3572 |
| Median + indicator | 0.3910 | 0.3576 |
| Group median (nbhd x type) | 0.4079 | 0.3592 |
| KNN (k=10) | 0.3958 | 0.3613 |
| Iterative (MICE) | 0.4644 | 0.3621 |

## Conclusion
- **Best reconstruction:** KNN (k=10). Location-aware methods recover building and neighbourhood values far better than a global median, because nearby lots and tracts resemble each other.
- **Best downstream:** Median + indicator for Ridge and Median for LightGBM. The downstream differences are small because the features most often missing are either structural (handled by the indicator) or have strong substitutes. Trees, in particular, barely care how gaps are filled.
- **Accurate filling is not the same as better predictions.** KNN reconstructs hidden values best, yet it doesn't beat median + indicator downstream and takes about 15 minutes instead of 1 second. Iterative (MICE) even hurts Ridge badly: it regresses values into gaps that are missing *by design* (apartment floor area, previous sale of a first-time sale), turning "not recorded" into invented numbers. The missing-indicator flag keeps that information instead.
- **Choice for the final pipeline:** median plus missing indicators. It matches or nearly matches the expensive methods, costs nothing at inference time (KNN has to keep the whole training set in memory), and is easy to explain in the viva.
