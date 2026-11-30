# CasaCast: Real Estate Price Prediction

**Problem ID:** PID 7 · **Team:** Nexus

CasaCast estimates past sale prices for one- to three-family homes in New York City. It also gives a price range and flags prices that need checking. It supports dates from January 2023 to December 2024. It is an academic project, not a live valuation service or an appraisal.

**[Read the final report (PDF)](deliverables/final_report/PID7_Nexus.pdf)**

| Team member | Roll number |
|---|---|
| Hemant Jagnani | BT2024226 |
| Surya Karthik | BT2024230 |
| Aryan Malik | BT2024006 |
| Aangir Doshi | BT2024078 |

## Main results

The project has 106,270 cleaned sales and 59 candidate features. The final model uses 30 features and combines Gradient Boosting, XGBoost, Random Forest and CatBoost. It was fixed before evaluation on 10,373 sales from 2024. [All results](reports/final_benchmark.csv)

| RMSLE | Average error (MAE) | Typical error (MdAPE) | R² |
|---:|---:|---:|---:|
| 0.4661 | $263,626 | 13.50% | 0.6098 |

The 80% price ranges covered 77.72% of the test sales. They covered only 49.44% of sales above $2 million and none of the 34 sales at or below $25,000. [Full evaluation](reports/final_evaluation.md)

## Run the app

You need Git, Python 3.12 or 3.14, and the data package `casacast-mac-runtime.zip`. Ask the project team for the package. It also works on Windows and is not stored in this public repository. You do not need to retrain the models.

**1. Download the code**

```shell
git clone https://github.com/AryanOg0209/ML_Project.git
cd ML_Project
```

**2. Install the packages on macOS or Linux**

```shell
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

**3. Restore and check the data.** Replace the example path with the location of your ZIP.

```shell
python -m src.restore_data runtime /path/to/casacast-mac-runtime.zip
python -m src.restore_data check
```

The command checks all ten files before installing any of them. It will not replace a different existing file. [File list and checksums](docs/RUNTIME_DATA_MANIFEST.csv)

**4. Start the app**

```shell
python -m src.cli serve --port 8000
```

Open [CasaCast](http://127.0.0.1:8000/) and choose **Load example**, then **Estimate property value**. The expected estimate is about **$687,066**. [Health check](http://127.0.0.1:8000/health)

To use the Streamlit app instead:

```shell
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

## Run the tests

```shell
python -m src.restore_data folds
python -m pytest -q
```

Five Phase 02 tests also need public source files. The next command downloads about 394 MB and stops if a published file no longer matches its saved checksum. The app does not need these files.

```shell
python -m src.restore_data sources
```

The Phase 02 dataset contains later property information and 2024 prices. Use it only for these tests, never for modelling. Restoring the app does not repeat the full research process. Full retraining needs more archived data and saved results. [Data sources](docs/DATA_SOURCES.md)

## If something goes wrong

| Problem | What to do |
|---|---|
| `/health` returns 503 | Run `python -m src.restore_data check`. If the data is ready, check that model or report files have not changed |
| Port 8000 is in use | Use another port, such as `--port 8010` |
| `libomp` is missing on a Mac with Homebrew | Run `brew install libomp` |
| No similar sales appear | Enter latitude, longitude and BBL. Sales end in December 2021 and exclude Staten Island |
| A source checksum fails | The publisher may have changed the file. Get the original copy; do not skip the check |

## Project guide

| Folder or file | Contents |
|---|---|
| `webapp/`, `app/` | Main web app and Streamlit app |
| `src/` | Data, modelling, evaluation and prediction code |
| `configs/`, `models/nyc/` | Settings and saved NYC models |
| `reports/` | Saved experiments, checks and final results |
| `tests/` | Automated tests |
| `deliverables/` | Final report and the files used to build it |
| `models/ames_legacy/`, `docs/ames_legacy/`, `reports/ames_legacy/` | Separate early prototype; not the final dataset. Some older Ames results are also in the main `reports/` folder |

### How it works

Dated public data → cleaning and feature checks → time-based splits → nine models and baselines → model combinations → 2023 price-range calibration → 2024 test → web app.

### Documentation

- [Method](docs/PREDICTION_CONTRACT.md) · [Architecture and app rules](docs/INFERENCE_CONTRACT.md) · [API](docs/API_CONTRACT.md)
- [Data sources](docs/DATA_SOURCES.md) · [Feature list](reports/phase03/canonical_schema.csv) · [Feature registry](docs/FEATURE_REGISTRY.csv) · [Leakage audit](reports/phase03/feature_leakage_audit.csv)
- [Model comparison](reports/final_benchmark.csv) · [Final evaluation](reports/final_evaluation.md) · [Locked model files](reports/selection_lock.json) · [Known limits](reports/phase13b/REMAINING_LIMITATIONS.md)
- [Requirement checklist](docs/REQUIREMENTS_TRACEABILITY.csv) · [Deliverables](DELIVERABLES.md) · [Release checks](RELEASE_VERIFICATION.md)
