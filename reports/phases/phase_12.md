# Phase 12 verification checkpoint

The frozen protocol and label-free forecasts for 10,373 transactions and 19 methods were checkpointed at `29145ac` before the one-time target read. The final holdout is marked EVALUATED. The original Phase 11 model and calibration hashes are unchanged. [Protocol and dataset hashes](../phase12/protocol_lock.json) · [Prediction receipt](../phase12/prediction_lock.json) · [Access ledger](../phase12/target_access.json)

The locked predictor measured 0.46605 RMSLE, $263,626 MAE and 13.50% MdAPE. Full and limited interval coverage was 77.72% and 76.63%. The full-mode interval covered 307 of 621 luxury sales and none of 34 extreme low-price sales. Preserve these limitations and the recorded discrepancy review rules. [Evaluation report](../final_evaluation.md)

T21 and the complete regression suite passed with 222 tests and 15 subtests. Reconciliation reproduced the saved tables and aggregate figures from the same predictions and audited snapshot without reopening the restricted target store. Phase 13 remains unstarted. [Verification evidence](../phase12/verification.json)
