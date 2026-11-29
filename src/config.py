from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "AmesHousing.csv"
NYC_RAW = ROOT / "data" / "raw" / "nyc"
PROCESSED = ROOT / "data" / "processed"
DATASET = PROCESSED / "nyc_sales.parquet"

# Chronological split (hedonic model, evaluated forward in time)
TRAIN_END = "2022-12"     # train: 2016-01 .. 2022-12
VAL_END = "2023-12"       # validation (tuning / early stopping): 2023
# test: 2024-01 .. latest (2025)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER_SEARCH = 15  # RandomizedSearchCV candidates per model

for d in (MODELS_DIR, REPORTS_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
