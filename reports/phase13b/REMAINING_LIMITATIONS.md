# Phase 13B remaining limitations

## Scientific replay still open

- Full replay of historical PLUTO, Census and ACRIS inputs, deduplication, historical availability and leakage checks. It needs more archived inputs than the test suite.
- `integrated_sales.parquet` matches saved aggregate tables, but it has no original file hash. It is for Phase 02 tests only.
- Rebuilding the comparable reference from its source.

## Need new independent data

- Any replacement model or interval method. The 2024 targets have already been used for evaluation, and Q4 2023 results have already been reviewed.
- Reliable interval claims for luxury, very-low-price, Manhattan and other weak groups. Warnings do not fix coverage.
- Valuations after December 2024.

## Data and model limits

- Retention is uneven in 2019 and 2024. Selection bias cannot be ruled out, and 2024 Q3 has only 122 evaluated sales.
- Recorded prices are not verified market values. Unusual transfers cannot all be identified.
- Saved 2024 serving comparisons all require review, so they show no directional price flag.
- The comparable reference does not cover Staten Island. Its last sale is from December 21, 2021. Matches must be no more than 1,095 days old, so fewer are available for later 2024 dates and none after December 20, 2024.
- Individual SHAP explanations are unavailable for the deployed ensemble.
- The added floor warning applies to the shared product adapter, not direct calls to the Phase 11 serving code.

## Not verified in Phase 13B

- New development experiments, full training reproduction, the full Phase 07 and Phase 09 analysis commands (saved prediction files are missing) or a full security audit.

**Next step:** restore the archived inputs, then run the historical-data and leakage replay. Do not mark Phase 13B complete or start Phase 14 automatically.
