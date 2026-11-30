# CasaCast web API and local setup

FastAPI serves the primary website and REST API. Streamlit is the analyst interface. Both call the Phase 13 adapter in `webapp/nyc_service.py`, which validates and translates raw requests into the frozen Phase 11 serving contract. The browser loads its charts, styles and borough boundaries locally. [Serving contract](INFERENCE_CONTRACT.md)

## Start the application

Use the same Python 3.12 environment and package versions as the verified checkout. Install `requirements.txt` in a virtual environment if needed. In PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Run the following commands from the repository root in separate shells for each surface.

```shell
python -m src.cli serve --port 8000
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open [the main website](http://127.0.0.1:8000/), [API explorer](http://127.0.0.1:8000/docs) or [the analyst dashboard](http://127.0.0.1:8501/). The checked-out reports and fitted artifacts are accompanied by local data outside Git:

- `data/processed/nyc/phase03/verified_v1/train/{2019,2020,2021}_{features,targets}.parquet`, `data/processed/nyc/phase03/verified_v1/validation/2022_{features,targets}.parquet` and `data/splits/phase04/verified/manifest.parquet` for the local market and example. The adapter confirms the published checksums before use.
- `data/processed/nyc/phase11/comparable_reference.parquet` for dated recorded-sale evidence. Use the verified local artifact matching the predictor lock. The comparable reference has data for four boroughs.

Keep the locked reports and model files in their repository locations. If the serving bundle fails verification, `/health` and prediction routes return 503. The final-test outcomes and row-level prediction file are unnecessary for serving. [Source provenance](DATA_SOURCES.md) · [Lock and data references](../reports/selection_lock.json)

## Endpoints

| Method and path | Request and response |
| --- | --- |
| `GET /health` | Readiness, lock ID and schema check. |
| `GET /api/meta` | Field IDs, labels, units, legal categories, limits, illustrative profile, lock ID and saved interval evidence. |
| `POST /api/predict` | A raw property request. Returns estimate, interval, date context, warnings, comparable evidence, discrepancy and model provenance. |
| `POST /api/whatif` | `property`, a supported `field`, 2–12 sorted unique `values` and optional `compare_modes`. Returns estimates and intervals by mode with dependent values recomputed. |
| `GET /api/market` | Optional `year`, `borough`, `property_type`, `published_by`. The trend and headline follow all filters. The map and borough table retain borough comparisons under the year, type and publication filters. |
| `GET /api/benchmark` | `view=final` or `view=development`. The final view supports `segment` and includes the published errors for 19 methods. The development view uses the temporal comparison table. |
| `GET /api/insights` | Published coverage, price-discrepancy counts, earlier efficiency and feature-group diagnostics, and two final figure URLs. |
| `GET /api/figures/{figure}` | Fixed names `prices` and `residuals`. Serves verified PNGs. |
| `GET /api/template.csv` | Download the CSV header and a labeled illustrative row. |
| `GET /api/review.csv` | Download the 2024 aggregate discrepancy review table. |
| `POST /api/batch` | Multipart field `file`. `output=json` includes preview rows and CSV text. `output=csv` returns a CSV attachment. |

## Valuation request

```json
{
  "valuation_date": "2023-10-01",
  "borough": "queens",
  "property_type": "single_family",
  "mode": "limited",
  "currency": "USD",
  "area_unit": "ft2",
  "fields": {"lotarea": 3000, "bldgarea": 1356, "yearbuilt": 1935, "unitsres": 1, "numfloors": 2}
}
```

Use the raw field IDs from `/api/meta`. Date strings use `YYYY-MM-DD`. Full-input clients supply `source_available_on` and certify that their historical sources were available by the valuation date. Use `null` or omit optional unknown attributes. Coordinates are WGS84 degrees. A valid ten-digit BBL and coordinates enable comparison search where the reference supports it. The BBL borough digit must match the requested borough. `run_id` is optional and, when supplied, must match the serving lock. A positive `observed_price_usd` with `observed_price_kind` set to `sale` or `listing` affects review after scoring. [Recorded request and response examples](../reports/phase13/http_examples.json)

`interval_usd` is a pair of endpoints or `null` when unavailable. `nominal_level` is the configured marginal interval target. Interpret `model_disagreement_log1p` as component dispersion on the log1p scale. The explanations describe historical associations. Individual SHAP attributions for the serving lock are unavailable. Review flags require interpretation alongside missing fields, observed coverage and OOD warnings. The 2024 historical-date warning indicates that calibration used 2023 data. Dates outside 2023–2024 are rejected.

## Market data and batch handling

The market's default dataset uses retrospective verified 2019–2022 NYC DOF development sales. A `published_by` date switches to the four-borough ACRIS reference and requires publication strictly before that date. Price summaries are shown for groups of at least 20 rows. The map uses a generalized WGS84 snapshot of the official borough polygons. [NYC Planning borough boundaries](https://data.cityofnewyork.us/d/gthc-hcne)

CSV uploads accept UTF-8 with an optional BOM, up to 100 rows and 256 KiB. Required headers are `input_id`, `valuation_date`, `borough`, `property_type`, `bldgarea` and `lotarea`. Optional names come from the template. Use a unique ID per row and one raw property per line. Rows keep their order and original CSV line index. Response columns include errors, USD predictions, bounds, model and lock, missing inputs and warnings. Leading spreadsheet formula characters in exported strings are escaped. Malformed request or schema returns 422, oversize returns 413, and a well-formed batch with invalid properties returns 200 with per-row errors.

## Phase 13B validation and errors

NaN, infinite and overflowing property values return 422. In a batch, they make only that row invalid. Leave an optional value blank, or use `null` in JSON, when it is unknown. Product responses add `range_extrapolation` and require review when floors fall outside the saved development range of 0.1–12. The estimate and interval do not change. Missing or changed research and market files return 503 without local details. [Setup and restoration](../reports/phase13b/RUNTIME_AND_DEPLOYMENT_REPORT.md)
