"""Helpers to load trained models / metadata and to run raw-space what-if predictions."""
import json
from copy import copy
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.config import MODELS_DIR
from src.data import featurize


@lru_cache(maxsize=1)
def load_meta() -> dict:
    return json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def load_model(name: str):
    return joblib.load(MODELS_DIR / load_meta()["models"][name])


def _load_xgboost(params, buffer):
    model = XGBRegressor(**params)
    model.load_model(buffer)
    return model


@dataclass
class _PortableXGBoost:
    model: XGBRegressor

    def __reduce__(self):
        # A plain joblib.load still returns an ordinary fitted sklearn pipeline.
        return _load_xgboost, (self.model.get_params(), self.model.get_booster().save_raw(raw_format="ubj"))


def save_model(pipe, path):
    """Use XGBoost's portable model format instead of its platform-specific snapshot."""
    model = pipe.named_steps["model"]
    if isinstance(model, XGBRegressor):
        pipe = copy(pipe)
        pipe.steps = [*pipe.steps[:-1], ("model", _PortableXGBoost(model))]
    joblib.dump(pipe, path, compress=3)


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
