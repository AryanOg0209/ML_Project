"""Portable model saving (adapted from Hemant Jagnani's fix on the Ames version).

XGBoost's default pickle is a platform-specific memory snapshot, so a model saved on macOS
can fail to load on Windows. `save_model` stores XGBoost boosters in XGBoost's own portable
UBJSON format inside the joblib file. A plain `joblib.load` still returns an ordinary fitted
sklearn Pipeline, so nothing that loads models needs to change.
"""
from copy import copy
from dataclasses import dataclass

import joblib
from xgboost import XGBRegressor


def _load_xgboost(params, buffer):
    model = XGBRegressor(**params)
    model.load_model(bytearray(buffer))
    return model


@dataclass
class _PortableXGBoost:
    model: XGBRegressor

    def __reduce__(self):
        return _load_xgboost, (self.model.get_params(), bytes(self.model.get_booster().save_raw(raw_format="ubj")))


def save_model(pipe, path):
    model = pipe.named_steps["model"]
    if isinstance(model, XGBRegressor):
        pipe = copy(pipe)
        pipe.steps = [*pipe.steps[:-1], ("model", _PortableXGBoost(model))]
    joblib.dump(pipe, path, compress=3)
