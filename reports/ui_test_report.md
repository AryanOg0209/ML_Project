# Phase 13 UI integration and verification

**Status: T22 passed.** Verified the local FastAPI website and secondary Streamlit analyst interface on 30 November 2026. FastAPI serves the application and its typed coursework API. The interface uses repository-local HTML, CSS, JavaScript and Canvas, extending the existing architecture without a frontend build or a third-party chart runtime. Both surfaces and the CSV endpoint share the same adapter around the Phase 11 predictor. [Setup and API contract](../docs/API_CONTRACT.md)

## Frozen evidence

Verified prerequisite commit `b79fd74`, all 23 published Phase 12 aggregate hashes, both figure hashes and the local label-free prediction file SHA-256 against the audit receipts. The serving bundle verified the fitted model artifacts, canonical schema, calibration binding and coverage support policy. Phase 13 used saved aggregates, development sales and the locked dated comparables. It made zero accesses to the 2023 calibration targets or 2024 final-test targets. The model and interval files have the same contents as the prerequisite. [Verification manifest](phase13/verification.json) · [Phase 12 audit](phase12/verification.json)

## Automated checks

| Command | Evidence |
| --- | --- |
| `python -m pytest -q -p no:cacheprovider --tb=short` | 231 tests and 15 subtests passed. |
| `python -m src.cli api-smoke` | Seven checks covered model readiness, lock verification, endpoints, validation, warnings, mode parity and inference. |
| `python -m src.cli ui-smoke` | Five checks covered local assets and aggregate charts, what-if, parity and a populated Streamlit form submission. |
| `python -m src.cli batch-test` | Three checks covered normal and malformed payloads, oversized and chunked bodies, spreadsheet injection, export and both input modes. |
| `python -m src.cli serve --port 8037` | Live loopback server startup, readiness, workflows and HTTP timings. |

Python, REST, Streamlit and CSV used the same property and date in each input mode. Point estimates and intervals matched numerically. Tests covered missing inputs, invalid units and categories, unsupported dates and geography, comparable availability before valuation, low and high observed-price review, scenario consistency, concurrent requests and a missing model. [Integration tests](../tests/test_phase13_ui.py) · [Full regression log](phase13/regression.txt) · [Recorded HTTP fixtures](phase13/http_examples.json)

## Browser verification

- FastAPI valuation ran the development-based Queens example. Limited inputs returned $687,066 and an 80% nominal interval of $502,850–$938,770. The page showed missing coordinates, thin spatial support and independent interval coverage. The illustrative input profile describes aggregate training inputs, with a real model result computed at request time. [Desktop at 1280 × 900](phase13/screenshots/valuation-desktop.jpg) · [Mobile at 390 × 844](phase13/screenshots/valuation-mobile.jpg)
- Market used the 2022 single-family filter and returned 12,142 sales with a $720,000 median. Quarterly trend, borough map and table rendered at both widths. [Desktop market](phase13/screenshots/market-desktop.jpg) · [Mobile market](phase13/screenshots/market-mobile.jpg) · [NYC Planning geography](https://data.cityofnewyork.us/d/gthc-hcne)
- Research switched between 2022 development and 2024 independent evidence and displayed the 621-case luxury subgroup. What-if rendered five scenarios each for full and limited input modes after validating the historical source date. Batch preview showed one priced row and one unsupported-date error and triggered a download. The methodology view displayed data sources and field definitions. [Research screenshot](phase13/screenshots/research-desktop.jpg)
- The analyst browser calculated $685,496 for the same example profile dated 31 December 2024, with an 80% nominal interval of $501,701–$936,624 and the 2023 calibration-year caution. [Analyst screenshot](phase13/screenshots/streamlit-analyst.jpg)
- Layout checks at widths 1280, 768 and 390 found no document-level horizontal scrolling. The mobile navigation was changed to wrap, the keyboard skip link now stays hidden until focused, and edge tick labels are constrained to the chart. The final application view logged zero browser errors during the last market and research checks.

## Local responsiveness and limitations

On a Windows loopback server with one Uvicorn worker and two BLAS threads, median HTTP time over ten distinct requests per mode was 26.81 ms for limited inputs and 71.24 ms for full inputs. Five repeats per mode produced cached medians of 1.41 ms and 1.20 ms respectively. A 100-row distinct full-input batch completed in 9.73 seconds. These measurements support the local 100-row limit. [Measured requests](phase13/latency.json)

The tested serving dates are 2023–2024. Independent coverage was 77.72% full and 76.63% limited at 80% nominal. Full-input coverage above $2 million was 49.44%. Both modes covered zero of the 34 sales at or below $25,000. The 2024 temporal warning puts observed-price discrepancies into review. Comparables use a dated reference for four boroughs and a table that omits addresses. Per-property SHAP for the locked predictor is unavailable. The research view describes the previous model's feature-group experiment and labels its model and period. Deployment verification was local. [Independent evaluation](final_evaluation.md)
