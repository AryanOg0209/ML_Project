# NYC development evaluation metrics

Compute every primary metric from aligned transaction IDs and original nominal dollar prices. Actual prices must be finite and positive. Predicted prices must be finite and nonnegative. A zero predicted price is permitted and counted. The residual is predicted minus actual.

- MAE is the mean absolute dollar residual. RMSE is the square root of the mean squared dollar residual.
- R-squared is one minus SSE divided by the sum of squared departures from the mean of actuals. It is undefined when actuals are constant.
- MAPE and MdAPE take the mean and median, respectively, of the absolute dollar residual divided by the corresponding actual sale price and multiplied by 100.
- RMSLE is root mean squared error on the log1p of the original dollar values. It is the primary score.
- Signed mean and median error measure direction. Additional diagnostics include median absolute dollar error, the 90th and 95th percentiles and the fractions within 5%, 10% and 20% of actual. Exact predictions are neither underpredictions nor overpredictions.
- Fold-specific Box-Cox RMSE uses the power fitted on each fold's training labels. The separate transformed output uses a one-dollar floor for a zero prediction so its Box-Cox value is defined. Comparisons across folds with different powers are descriptive.

Compute pooled statistics from scores for all rows and unweighted fold means and sample standard deviations separately. A fold with constant actuals or a one-fold standard deviation has no defined score for the relevant statistic. One independent development holdout uses frozen 2022 rows. Candidate tuning uses the earlier five expanding-window folds.

For uncertainty, jointly resample calendar weeks within each partition with replacement using the same draws across all candidates. Recompute MAE, RMSE, RMSLE and R-squared per draw. Report 95% paired percentile intervals for model-minus-comparison differences using 1,000 draws and seed 42. Week resampling preserves dependences within a week but can miss repeat sales across weeks, broader price cycles and spatial dependence. These are conditional development intervals and exclude search-selection uncertainty.

The model selection score is pooled OOF RMSLE. Report USD MAE and RMSE, plus Q1 and Q5 errors on the frozen development thresholds. A candidate within 0.001 RMSLE with a paired interval containing zero is a near tie. Measured inference cost breaks a near tie, with material tail deterioration flagged before locking a model. [Versioned metric policy](../configs/phase06_evaluation.json)
