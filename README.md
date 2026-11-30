# CasaCast · NYC property valuation and research

CasaCast estimates historical nominal USD sale prices for one- to three-family properties across New York City. The application serves historical dates in 2023 and 2024 and includes development-era market trends, model benchmarks, what-if analysis and CSV batch valuation.

## Run locally

Use the repository's Python environment and install `requirements.txt` if needed. From the repository root, with the verified local data described in the API contract available, run:

```shell
python -m src.cli serve
```

Open [CasaCast at 127.0.0.1:8000](http://127.0.0.1:8000/). The secondary analyst interface starts with `python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1`. Both surfaces use the same Phase 11 serving adapter. [Setup and API contract](docs/API_CONTRACT.md)

## Evaluation and scope

The locked full-input predictor had 0.46605 RMSLE and $263,626 MAE on 10,373 independent 2024 transactions. At 80% nominal, observed coverage was 77.72% with full inputs and 76.63% with limited inputs. Full-input coverage above $2 million was 49.44%. The intervals covered none of the 34 sales at or below $25,000. Use the application for historical and academic analysis. [Independent evaluation](reports/final_evaluation.md)

## Project status

- [Phase 13 browser and integration evidence](reports/ui_test_report.md)
- [Implementation masterplan](docs/IMPLEMENTATION_MASTERPLAN.md)
- [Current state and contributor handoff](docs/AI_HANDOFF.md)
- [NYC data provenance](docs/DATA_SOURCES.md)

The original Ames study is retained as a legacy research track. [Ames artifacts](reports/ames_legacy) · [Historical technical guide](ONBOARDING_GUIDE.md)
