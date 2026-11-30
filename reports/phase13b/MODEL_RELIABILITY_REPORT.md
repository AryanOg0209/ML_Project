# Phase 13B model reliability

## Original 2024 evaluation

These are the original Phase 12 results for 10,373 sales. They were not recalculated from row-level data. [Benchmark](../final_benchmark.csv)

| Mode | RMSLE | MAE | MdAPE | R² | Mean bias | 80% interval coverage |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0.46605 | $263,626 | 13.50% | 0.6098 | -$27,125 | 77.72% |
| Limited | 0.46798 | $288,443 | 16.72% | 0.5509 | -$118,756 | 76.63% |

## Existing Q4 2023 interval comparison

This is existing exploratory evidence, not a new independent test. The source was the saved 4,361-row forward check. No method was fitted or selected in Phase 13B. [Data, including widths and misses](interval_methods_2023q4.csv)

| Full-mode group | Rows | Global (locked) | Adaptive | Borough | Signed |
|---|---:|---:|---:|---:|---:|
| All | 4,361 | 80.9% | 80.5% | 80.7% | 80.2% |
| Brooklyn | 1,201 | 73.4% | 75.0% | 79.6% | 74.6% |
| Manhattan | 40 | 55.0% | 65.0% | 55.0% | 65.0% |
| Above $2M (diagnostic only) | 205 | 51.7% | 58.5% | 60.5% | 45.4% |
| At or below $25k (diagnostic only) | 9 | 0% | 0% | 0% | 0% |

Borough intervals had better Brooklyn coverage in this check. Their overall mean width was $645,967, compared with $636,026 for global intervals. Manhattan has only 174 calibration rows, below the required 300, so its borough method uses the global interval. None of the four methods reaches 80% for sales above $2 million. Actual price groups are for diagnosis only and must not be used to choose an interval at prediction time.

In this Q4 check, 41.9% of sales above $2 million were above the full-mode global interval, and the median point error was -$597,153. This is consistent with underprediction, but the aggregates cannot separate bias from changing variance, time shifts or sample effects.

**Decision:** keep the locked model and global intervals. A new method needs a fixed protocol and unused evaluation data. CQR, calibration by predicted price or property type, robust objectives and recency weighting were not newly tested. The 80% target is not the probability that an individual property's price falls in its interval. Conditional coverage is not guaranteed when the market changes.

## Other checks

Observed prices did not change tested estimates or intervals. The model reproduced the saved Phase 13 examples. An anomaly flag does not prove that a property is overvalued or undervalued. In the saved 2024 results, [all serving comparisons require review](../final_anomalies.csv).
