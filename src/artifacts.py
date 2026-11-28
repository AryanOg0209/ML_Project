"""Helpers to load trained models / metadata and to run raw-space what-if predictions."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.data import featurize


@lru_cache(maxsize=1)
def load_meta() -> dict:
    return json.loads((MODELS_DIR / "metadata.json").read_text())


@lru_cache(maxsize=None)
def load_model(name: str):
    return joblib.load(MODELS_DIR / load_meta()["models"][name])


def predict_price(pipe, raw_rows: pd.DataFrame) -> np.ndarray:
    """Raw (un-featurized) rows -> predicted price in USD."""
    return np.expm1(pipe.predict(featurize(raw_rows)))


def raw_partial_dependence(pipe, raw_rows: pd.DataFrame, col: str, grid) -> np.ndarray:
    """Average predicted price as `col` is swept across `grid` for every house.
    Edits the RAW column and re-featurizes, so engineered features (TotalSF,
    QualxArea, HouseAge, ...) stay consistent with the edit."""
    out = []
    for v in grid:
        r = raw_rows.copy()
        r[col] = v
        out.append(predict_price(pipe, r))
    return np.array(out)  # shape (len(grid), n_rows), gives both ICE and PDP
