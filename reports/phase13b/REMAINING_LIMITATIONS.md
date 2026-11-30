# Phase 13B remaining limitations

## Blocked by missing files

- Production predictions and full API, batch, Streamlit and comparable tests. Restore the files in [restoration_manifest.csv](restoration_manifest.csv).
- Replay of source checksums, joins, deduplication, historical availability and leakage checks.
- New development experiments on error causes, models and intervals.

## Need new independent data

- Any replacement model or interval method. The 2024 targets have already been used for evaluation, and Q4 2023 results have already been reviewed.
- Reliable interval claims for luxury, very-low-price, Manhattan and other weak groups. Warnings do not fix coverage.
- Valuations after December 2024.

## Data and model limits

- Retention is uneven in 2019 and 2024. Selection bias cannot be ruled out, and 2024 Q3 has only 122 evaluated sales.
- Recorded prices are not verified market values. Unusual transfers cannot all be identified.
- Saved 2024 serving comparisons all require review, so they show no directional price flag.
- The comparable reference does not cover Staten Island.
- Individual SHAP explanations are unavailable for the deployed ensemble.
- The added floor warning applies to the shared product adapter, not direct calls to the Phase 11 serving code.

## Not verified in Phase 13B

- Python 3.12 setup, full training reproduction, live production predictions, browser behavior or a full security audit.

**Next step:** restore the verified files and rerun the audit and full test suite. Do not mark Phase 13B complete or start Phase 14 automatically.
