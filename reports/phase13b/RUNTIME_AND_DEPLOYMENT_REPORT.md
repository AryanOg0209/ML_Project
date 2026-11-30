# Phase 13B runtime and deployment

## Production result

All 10 runtime files are restored and verified. The normal server reported `ready`, and all 51 HTTP checks passed on Python 3.14.5. In that run, a 100-row full-input batch took 4.61 seconds over HTTP, without BBLs or coordinates and therefore without comparable lookup. [Log](production_http_e2e.txt) The full suite also ran on Python 3.12.4.

On macOS or Linux, use this remediation branch until its line-ending fix is merged. In a clean copy of `main` at `241ecd3` on this Mac, the required evidence check failed before any external data was needed.

The full test suite also needs the Phase 02 and Phase 04 files described in the [test report](END_TO_END_TEST_REPORT.md). They are not needed to run the app.

## Earlier measurements without comparable data

These Python 3.14 results come from one Mac and one short run. They use real models but **exclude comparable lookup, HTTP and full production startup**. They are not directly comparable with Phase 13's 9.73-second result. [Raw results](runtime.json)

| Measure | Limited | Full |
|---|---:|---:|
| Warm prediction, median | 14.0 ms | 44.8 ms |
| Warm prediction, 95th percentile | 14.7 ms | 47.9 ms |
| 100-row batch | 1.46 s | 4.57 s |
| Maximum difference across 40 repeats | $0 | $0 |
| Maximum serial/concurrent difference, 12 requests | $0 | $0 |

Model hash checks and loading took 0.105 seconds after imports, with no control over the operating system's file cache. Process peak memory was 359 MB. The Phase 11 model directory is 22.5 MB. In a separate test, one full-mode comparison differed by about 4e-10 USD. Comparable lookup, preprocessing alone, API timing, and disk or temporary-file use were not measured. No speed changes were made and the 100-row limit is unchanged.

## Set up a checkout

Run from the repository root. Python 3.12 is the documented version. The full suite gave the same totals on 3.12.4 and 3.14.5.

```shell
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m src.phase13b_audit
```

On the computer that has the verified data, run this from the project root to package the 11 files needed for serving and the first missing Phase 08 input:

```shell
tar -czf casacast_data.tar.gz data/processed/nyc/phase11/comparable_reference.parquet data/processed/nyc/phase03/verified_v1/train/2019_features.parquet data/processed/nyc/phase03/verified_v1/train/2019_targets.parquet data/processed/nyc/phase03/verified_v1/train/2020_features.parquet data/processed/nyc/phase03/verified_v1/train/2020_targets.parquet data/processed/nyc/phase03/verified_v1/train/2021_features.parquet data/processed/nyc/phase03/verified_v1/train/2021_targets.parquet data/processed/nyc/phase03/verified_v1/validation/2022_features.parquet data/processed/nyc/phase03/verified_v1/validation/2022_targets.parquet data/splits/phase04/verified/manifest.parquet data/splits/phase04/verified/summary.json
```

This package leaves out the 2024 target files. The Phase 02 tests need more files, including 2024 sales data. Transfer those separately, only where access is allowed.

1. Get the files in [restoration_manifest.csv](restoration_manifest.csv) from the verified project machine. Keep the listed paths and check data licences before sharing them.
2. Restore `comparable_reference.parquet` first. Every prediction needs it. The eight development files and `manifest.parquet` are also needed for metadata, the CSV template and market views.
3. Run the audit again. Files with a recorded hash must show `VERIFIED`. Two entries have no recorded hash in the manifest and must be checked separately.
4. Run `.venv/bin/python -m pytest -q`, then `.venv/bin/python -m src.cli serve`. Check that `/health` returns 200.

The manifest covers known serving inputs and the missing files identified by these tests. It is **not a complete list for retraining or full scientific replay**. Do not use the older V2 `nyc_sales.parquet` as a replacement.

A source search found no hardcoded home-directory paths in the searched Python, JSON and YAML files. Some historical manifests use Windows separators. Dependency installation, tests and the production server check were runtime checks, not a full clean-environment reproduction.
