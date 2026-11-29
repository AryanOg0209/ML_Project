# Analysis E: error analysis

Errors below are for **Ensemble (val-weighted)** unless stated otherwise. The figures compare 7 models.
## Where the models fail
- **Price extremes:** MdAPE 47% on the cheapest 2% and 37% on the most expensive 2%, vs 16% in the 10-50% band. The cheapest sales are over-predicted (bias +46%) and luxury sales under-predicted (-34%).
- **Distressed and unusual sales:** sales far below their neighbourhood's past level (< 40%) carry the largest errors and a strong positive bias. Many are probably non-arm's-length or distressed transfers that passed the cleaning rules. The model is right that the property is worth more, and the deed price is the anomaly. This is exactly what the mispricing screener is meant to surface.
- **Property type:** best on House (17%), worst on Co-op (19%). Apartments have no recorded unit size, so two units in the same building get almost the same prediction whatever their floor or size.
- **Borough:** best in Staten Island (15%), worst in Manhattan (22%).
- **Repeat sales** are much easier: MdAPE 14% vs 20% for first-in-data sales, because the previous deed price anchors the estimate.
- **Time:** 2024: 17.2%, 2025: 19.0%. Error grows slowly as the test date moves away from the end of training.
## Do the models fail on the same sales?
- Residuals are highly correlated across models (mean pairwise r = 0.86), and their worst-5% sets overlap heavily. The hardest sales are hard for every model, which points to missing information in the data rather than a weakness of one algorithm. It also caps what an ensemble can gain. The Decision Tree and the baseline are the least correlated, so they make different mistakes.
## Implications
- Report a **range**, not just a point: the web app's 80% interval comes from these test residuals, per model and property type.
- Luxury and distressed sales need a human in the loop. The screener flags them instead of trusting a single number.
