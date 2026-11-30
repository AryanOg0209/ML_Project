# Phase 11 verification

Phase 11 selected and froze `geometry_acs_reduced_no_lightgbm` for full inputs and `limited_gbm` for limited inputs. The two approved checkpoints verified before fitting. Phase 03 cleaned partitions and all three Phase 04 split files were reproduced against their checksums. All 73,299 rows in the strict development roles were used for the locked base refits. Nine fixed comparator fits are preserved. [Prerequisites](../phase11/prerequisites.json) · [Registry](../phase11/final_candidate_registry.json)

The authorized 2023 calibration read took place after the predictor lock. The 80% nominal interval achieved **80.85%** full-mode and **80.49%** limited-mode coverage on the forward Q4 check. The full-year calibration is version-bound to the same predictor. No point correction or final-test evaluation was performed. [Calibration](../calibration_report.md) · [Anomaly validation](../anomaly_validation.md) · [Comparables](../comparables_study.md)

T19 and T20 passed, including the command-line smoke test and serving serialization. The full regression suite has one historical Phase 08 test blocked by missing ignored forecast caches. Phase 08's committed outputs and the previously approved verification remain available. [T19–T20 and regression logs](../phase11/verification.json)

Phase 12 awaits explicit authorization. The 2024 targets remain sealed.

## Targeted verification checkpoint

The follow-up reproduced both input modes and the original forward check, added the property-purged check and measured fixed interval alternatives. The fitted serving parameters remain frozen. The Phase 08 historical cache dependency was resolved by reconstruction of the selected forecast and a reconciled nested receipt. The complete regression suite now passes and Phase 11 is fully verified. The 2024 targets remain sealed. [Regression evidence](../phase11/remediation_tests.txt) · [Calibration audit](../calibration_report.md)
