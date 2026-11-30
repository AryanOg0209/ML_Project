# Phase 05 preprocessing, encoding and target transformation

Phase 04 prerequisite checkpoint is 4e54fd8. The three split manifests reproduced byte for byte in a separate directory. The chronological roles remain 50,906 train, 22,393 independent 2022 validation, 17,377 calibration and 10,373 final. The source development files contain 77,935 rows before primary exclusions and the verified feature roster has 59 fields. The screened candidates were compared on 34,201 identical development OOF rows from the five expanding windows.

See [preprocessing decisions](../preprocessing_decisions.md) for the measured comparison and common settings. Aggregate metrics, masks, price segments, condition numbers, approximate tests and residual plots are under [phase05](../phase05). Private fold row predictions remain in the ignored local cache under data/processed/nyc/phase05/cache. Prediction caches are verified by SHA-256 and exact validation ID order.

## Replay commands

Run from the project root using the project Python environment.

```text
python -m src.cli validate-splits --repeat data/splits/phase04/repeat
python -m src.cli preprocess-study
python -m src.cli target-study
python -m src.phase05_report
python -m src.phase05_supplement
python -m src.nyc_acris
python -m src.phase05_historical_encoding
python -m src.phase05_verify
python -m pytest -q -p no:cacheprovider
```

The NYC ACRIS requests save successful public response pages locally, one file per query. The network acquisition can be restarted and preserves completed pages. Its historical prices are a diagnostic source with strict exact-match and availability rules. Native gaps, unsupported boroughs and later corrections reduce coverage. No training or scoring procedure in Phase 05 read 2023 or 2024 target stores.

The verifier passed the 70 imputation/encoding rows, 30 target rows, 19 supplemental rows and 10 historical encoding rows. It verified 59 feature columns, all 101,049 active records, the frozen split digests and the ACRIS join. The regression suite passed 160 tests and 15 subtests with three expected constant-input warnings for Spearman diagnostics. [Artifact hashes](../phase05/verification.json)
