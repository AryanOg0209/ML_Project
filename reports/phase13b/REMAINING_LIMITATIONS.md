# Phase 13B remaining limitations

## Blocked by missing files

- Five Phase 02 tests and one Phase 08 test. See the files marked `MISSING` in [restoration_manifest.csv](restoration_manifest.csv). Phase 08 may need more files.
- Replay of source checksums, joins, deduplication, historical availability and leakage checks.
- Rebuilding the comparable reference from its source.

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

- New development experiments, full training reproduction, browser behavior or a full security audit.

**Next step:** restore the remaining files, then rerun the audit and full test suite. Do not mark Phase 13B complete or start Phase 14 automatically.
