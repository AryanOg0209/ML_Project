"""Model zoo: baselines, linear models, PCA, trees, bagging, five boosting algorithms.

Every model is a full sklearn Pipeline (preprocessing + estimator), so the same raw
DataFrame goes in everywhere and all learned preprocessing is fit on training data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import RANDOM_STATE as RS
from src.features import OLS_CORE, build_preprocessor


class NeighbourhoodMedian(BaseEstimator, RegressorMixin):
    """Median training log-price per (neighbourhood, property type), falling back to
    (borough, type) and then the global median. The brief's key baseline."""

    def fit(self, X, y):
        d = X[["neighborhood", "borough_name", "ptype"]].assign(y=np.asarray(y))
        self.l1_ = d.groupby(["neighborhood", "ptype"])["y"].median()
        self.l2_ = d.groupby(["borough_name", "ptype"])["y"].median()
        self.g_ = float(np.median(y))
        return self

    def predict(self, X):
        k1 = pd.MultiIndex.from_frame(X[["neighborhood", "ptype"]])
        k2 = pd.MultiIndex.from_frame(X[["borough_name", "ptype"]])
        p = pd.Series(self.l1_.reindex(k1).values)
        p = p.fillna(pd.Series(self.l2_.reindex(k2).values)).fillna(self.g_)
        return p.values


def _tree_prep():
    return build_preprocessor(scale=False)


# name -> (family, pipeline factory, search space for RandomizedSearch on the val split)
MODEL_SPECS = {
    "Median (baseline)": ("Baseline", lambda: Pipeline([("model", DummyRegressor(strategy="median"))]), {}),
    "Neighbourhood median (baseline)": ("Baseline", lambda: Pipeline([("model", NeighbourhoodMedian())]), {}),
    "OLS core-5 (baseline)": ("Baseline", lambda: Pipeline([
        ("prep", build_preprocessor(OLS_CORE, [], scale=True)), ("model", LinearRegression())]), {}),
    "Ridge": ("Linear", lambda: Pipeline([("prep", build_preprocessor()), ("model", Ridge())]),
              {"model__alpha": loguniform(0.1, 300)}),
    "PCA + Ridge": ("PCA", lambda: Pipeline([("prep", build_preprocessor()),
                                             ("pca", PCA(n_components=0.95, random_state=RS)),
                                             ("model", Ridge())]),
                    {"model__alpha": loguniform(0.1, 300),
                     "pca__n_components": [10, 20, 30, 45, 60, 0.90, 0.95, 0.99]}),
    "Decision Tree": ("Tree", lambda: Pipeline([("prep", _tree_prep()),
                                                ("model", DecisionTreeRegressor(random_state=RS))]),
                      {"model__max_depth": randint(8, 26), "model__min_samples_leaf": randint(5, 80),
                       "model__max_features": [None, 0.7, 0.5]}),
    "Random Forest": ("Bagging", lambda: Pipeline([("prep", _tree_prep()), ("model", RandomForestRegressor(
                          n_estimators=120, random_state=RS, n_jobs=-1))]),  # depth-capped: file < 100 MB
                      {"model__max_features": [0.2, 0.33, 0.5], "model__min_samples_leaf": randint(8, 25),
                       "model__max_depth": [14, 17, 20], "model__max_samples": [0.5, 0.7]}),
    "AdaBoost": ("Boosting", lambda: Pipeline([("prep", _tree_prep()), ("model", AdaBoostRegressor(
                     estimator=DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=RS),
                     n_estimators=100, random_state=RS))]),
                 {"model__learning_rate": loguniform(0.01, 0.5), "model__loss": ["linear", "square"],
                  "model__estimator__max_depth": randint(6, 12)}),
    "Gradient Boosting": ("Boosting", lambda: Pipeline([("prep", _tree_prep()), ("model", GradientBoostingRegressor(
                              n_estimators=300, subsample=0.7, random_state=RS))]),
                          {"model__learning_rate": loguniform(0.05, 0.3), "model__max_depth": randint(4, 8),
                           "model__min_samples_leaf": randint(10, 80), "model__max_features": [0.3, 0.5, None]}),
    "XGBoost": ("Boosting", lambda: Pipeline([("prep", _tree_prep()), ("model", XGBRegressor(
                    n_estimators=1500, tree_method="hist", n_jobs=-1, random_state=RS))]),
                {"model__learning_rate": loguniform(0.02, 0.15), "model__max_depth": randint(5, 11),
                 "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.4, 0.6),
                 "model__reg_lambda": loguniform(0.3, 30), "model__min_child_weight": randint(1, 30)}),
    "LightGBM": ("Boosting", lambda: Pipeline([("prep", _tree_prep()), ("model", LGBMRegressor(
                     n_estimators=1500, n_jobs=-1, random_state=RS, verbose=-1, subsample_freq=1))]),
                 {"model__learning_rate": loguniform(0.02, 0.15), "model__num_leaves": randint(31, 255),
                  "model__min_child_samples": randint(10, 100), "model__subsample": uniform(0.6, 0.4),
                  "model__colsample_bytree": uniform(0.4, 0.6), "model__reg_lambda": loguniform(0.01, 30)}),
    "CatBoost": ("Boosting", lambda: Pipeline([("prep", _tree_prep()), ("model", CatBoostRegressor(
                     iterations=1500, random_seed=RS, thread_count=-1, verbose=0, allow_writing_files=False))]),
                 {"model__learning_rate": loguniform(0.03, 0.2), "model__depth": randint(6, 10),
                  "model__l2_leaf_reg": loguniform(1, 20)}),
}

# Models whose fit cost grows fast with rows: tuned on a smaller stratified sample.
SLOW = {"Random Forest", "AdaBoost", "Gradient Boosting"}


def make(name: str, params: dict | None = None) -> Pipeline:
    pipe = MODEL_SPECS[name][1]()
    if params:
        pipe.set_params(**params)
    return pipe


def count_complexity(pipe: Pipeline) -> tuple[str, int]:
    m = pipe.named_steps["model"]
    try:
        if hasattr(m, "coef_"):
            return "coefficients", int(np.size(m.coef_))
        if hasattr(m, "tree_"):
            return "tree nodes", int(m.tree_.node_count)
        if isinstance(m, (RandomForestRegressor, AdaBoostRegressor)):
            return "tree nodes", int(sum(e.tree_.node_count for e in m.estimators_))
        if isinstance(m, GradientBoostingRegressor):
            return "tree nodes", int(sum(e[0].tree_.node_count for e in m.estimators_))
        if isinstance(m, XGBRegressor):
            return "tree nodes", int(len(m.get_booster().trees_to_dataframe()))
        if isinstance(m, LGBMRegressor):
            return "tree nodes", int(sum(2 * t["num_leaves"] - 1 for t in m.booster_.dump_model()["tree_info"]))
        if isinstance(m, CatBoostRegressor):
            return "tree nodes", int(m.tree_count_ * (2 ** (m.get_params()["depth"] + 1) - 1))
        if isinstance(m, NeighbourhoodMedian):
            return "lookup cells", int(len(m.l1_) + len(m.l2_))
    except Exception:
        pass
    return "n/a", 0
