"""Inference service shared by the web app (FastAPI) and the Streamlit dashboard.

Everything a frontend needs: load models once, predict for one house or many,
explain a prediction with SHAP, find comparable sales, and run what-if sweeps.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.artifacts import load_meta, load_model
from src.config import REPORTS_DIR
from src.data import _clean_name, featurize, load_raw, remove_outliers

QUAL_LEVELS = ["Ex", "Gd", "TA", "Fa", "Po"]


@lru_cache(maxsize=1)
def models() -> dict:
    return {name: load_model(name) for name in load_meta()["models"]}


@lru_cache(maxsize=1)
def dataset() -> pd.DataFrame:
    return remove_outliers(load_raw())


@lru_cache(maxsize=1)
def benchmark() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "benchmark.csv")


@lru_cache(maxsize=1)
def residual_bands() -> dict:
    """Per-model 10th/90th percentile of log(actual/pred) on the TEST set, giving an 80% band."""
    p = pd.read_csv(REPORTS_DIR / "test_predictions.csv", index_col=0)
    return {m: np.percentile(np.log(p["y_true"] / p[m]), [10, 90]).tolist()
            for m in p.columns if m != "y_true"}


def make_house(overrides: dict) -> dict:
    """Start from the typical training house, apply user inputs, keep dependent fields coherent."""
    defaults = load_meta()["ui_defaults"]
    r = dict(defaults)
    for k, v in overrides.items():
        if k not in defaults or v is None:
            continue
        if isinstance(defaults[k], (int, float)):
            v = float(v)
            if not np.isfinite(v):
                raise ValueError(f"{k} must be finite")
        elif not isinstance(v, str):
            raise ValueError(f"{k} must be a category name")
        r[k] = v
    if overrides.get("GrLivArea") is not None and not any(
        overrides.get(c) is not None for c in ("1stFlrSF", "2ndFlrSF", "LowQualFinSF")
    ):
        scale = r["GrLivArea"] / (r["1stFlrSF"] + r["2ndFlrSF"] + r["LowQualFinSF"])
        for c in ("1stFlrSF", "2ndFlrSF", "LowQualFinSF"):
            r[c] *= scale
    r["GrLivArea"] = r["1stFlrSF"] + r["2ndFlrSF"] + r.get("LowQualFinSF", 0)
    if r["GrLivArea"] <= 0:
        raise ValueError("Living area must be positive")
    if r["TotalBsmtSF"] <= 0:
        r.update(TotalBsmtSF=0, BsmtFinSF1=0, BsmtFinSF2=0, BsmtUnfSF=0, BsmtFullBath=0, BsmtHalfBath=0)
        for c in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]:
            r[c] = "None"
    else:
        r["BsmtFinSF1"] = np.clip(r["BsmtFinSF1"], 0, r["TotalBsmtSF"])
        remaining = r["TotalBsmtSF"] - r["BsmtFinSF1"]
        r["BsmtFinSF2"] = np.clip(r["BsmtFinSF2"], 0, remaining)
        r["BsmtUnfSF"] = remaining - r["BsmtFinSF2"]
        if r["BsmtQual"] == "None":
            r["BsmtQual"] = "TA"
    if r["GarageCars"] <= 0:
        r.update(GarageCars=0, GarageArea=0)
        for c in ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]:
            r[c] = "None"
    else:
        if overrides.get("GarageArea") is None:
            r["GarageArea"] = r["GarageCars"] * 260.0
        if r["GarageType"] == "None":
            r.update(GarageType="Attchd", GarageFinish="Unf", GarageQual="TA", GarageCond="TA")
    if r["Fireplaces"] == 0:
        r["FireplaceQu"] = "None"
    elif r["FireplaceQu"] == "None":
        r["FireplaceQu"] = "TA"
    r["TotRmsAbvGrd"] = max(r["TotRmsAbvGrd"], r["BedroomAbvGr"] + 2)
    r["YearRemodAdd"] = max(r["YearRemodAdd"], r["YearBuilt"])
    return r


def predict_all(house: dict) -> dict:
    X = featurize(pd.DataFrame([house]))
    return {m: float(np.expm1(p.predict(X))[0]) for m, p in models().items()}


def explain(model_name: str, house: dict, top: int = 10):
    """SHAP contributions for one house, aggregated to original features.
    Returns (list of {feature, value, pct}, baseline price), or None if unsupported."""
    import shap

    pipe = models()[model_name]
    if "pca" in pipe.named_steps or model_name == "AdaBoost":
        return None
    prep, mdl = pipe.named_steps["prep"], pipe.named_steps["model"]
    Z = prep.transform(featurize(pd.DataFrame([house])))
    if model_name.startswith("Ridge"):
        bg = prep.transform(featurize(dataset().sample(200, random_state=0)))
        sv = shap.LinearExplainer(mdl, bg)(Z)
    else:
        sv = _tree_explainer(model_name)(Z)
    meta = load_meta()
    cat = sorted(meta["cat_cols"], key=len, reverse=True)
    names = prep.get_feature_names_out()
    orig = [n if n in meta["num_cols"] else next((c for c in cat if n.startswith(c + "_")), n) for n in names]
    s = pd.Series(np.ravel(sv.values[0]), index=orig).groupby(level=0).sum()
    s = s.reindex(s.abs().sort_values(ascending=False).index)
    head, rest = s.head(top), s.iloc[top:].sum()
    items = [{"feature": f, "value": _display_value(f, house), "pct": float((np.exp(v) - 1) * 100)}
             for f, v in head.items()]
    items.append({"feature": f"{len(s) - top} other features", "value": "", "pct": float((np.exp(rest) - 1) * 100)})
    return items, float(np.expm1(np.ravel(sv.base_values)[0]))


@lru_cache(maxsize=None)
def _tree_explainer(model_name):
    import shap
    return shap.TreeExplainer(models()[model_name].named_steps["model"])


def _display_value(feature: str, house: dict) -> str:
    derived = {
        "TotalSF": house["TotalBsmtSF"] + house["1stFlrSF"] + house["2ndFlrSF"],
        "HouseAge": house["YrSold"] - house["YearBuilt"],
        "RemodAge": house["YrSold"] - house["YearRemodAdd"],
        "QualxArea": house["OverallQual"] * house["GrLivArea"],
        "TotalBath": house["FullBath"] + 0.5 * house["HalfBath"] + house["BsmtFullBath"] + 0.5 * house["BsmtHalfBath"],
    }
    v = derived.get(feature, house.get(feature, ""))
    if feature.startswith("Year") or feature in ("YrSold", "MoSold", "MSSubClass", "GarageYrBlt"):
        return str(int(v)) if isinstance(v, (int, float)) else str(v)
    if isinstance(v, float):
        return f"{v:,.0f}" if v == int(v) else f"{v:,.1f}"
    return str(v)


def comparables(house: dict, k: int = 6) -> pd.DataFrame:
    data = dataset()
    cand = data[data["Neighborhood"] == house["Neighborhood"]]
    if len(cand) < k:
        cand = data
    dist = (((cand["GrLivArea"] - house["GrLivArea"]) / 500) ** 2
            + (cand["OverallQual"] - house["OverallQual"]) ** 2
            + ((cand["YearBuilt"] - house["YearBuilt"]) / 15) ** 2)
    cols = ["Neighborhood", "GrLivArea", "TotalBsmtSF", "OverallQual", "YearBuilt", "BedroomAbvGr",
            "FullBath", "GarageCars", "YrSold", "SalePrice"]
    return cand.loc[dist.nsmallest(k).index, cols]


def what_if(house: dict, feature: str, grid, model_names) -> dict:
    """Vary one raw attribute across `grid` and return each model's predicted prices."""
    out = {m: [] for m in model_names}
    rows = []
    for v in grid:
        r = dict(house)
        if feature == "GrLivArea":  # change living area via the floors, keeping their ratio
            for c in ("1stFlrSF", "2ndFlrSF", "LowQualFinSF"):
                r[c] = house[c] * v / house["GrLivArea"]
        elif feature == "GarageCars":
            area_per_car = house["GarageArea"] / house["GarageCars"] if house["GarageCars"] else 260
            r.update(GarageCars=v, GarageArea=v * area_per_car)
        else:
            r[feature] = v
        rows.append(make_house(r))
    X = featurize(pd.DataFrame(rows))
    for m in model_names:
        out[m] = np.expm1(models()[m].predict(X)).tolist()
    return out


def predict_frame(df: pd.DataFrame, model_names) -> tuple[pd.DataFrame, list[str]]:
    """Batch prediction for an uploaded CSV (original or tidy column names)."""
    df = df.copy()
    if df.empty:
        raise ValueError("The CSV has no rows")
    df.columns = [_clean_name(c) for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed")])
    defaults = load_meta()["ui_defaults"]
    if not df.columns.is_unique:
        raise ValueError("Duplicate column names after removing spaces and slashes")
    if not any(c in df for c in defaults):
        raise ValueError("The CSV needs at least one Ames housing attribute")
    if "SalePrice" in df:
        prices = pd.to_numeric(df["SalePrice"], errors="raise")
        known = prices.dropna()
        if not np.isfinite(known).all() or (known <= 0).any():
            raise ValueError("Provided SalePrice values must be finite and positive")
        df["SalePrice"] = prices
    missing = [c for c in defaults if c not in df.columns]
    for c in missing:
        df[c] = defaults[c]
    X = featurize(df)
    for m in model_names:
        df[f"pred_{m}"] = np.expm1(models()[m].predict(X)).round(0)
    return df, missing
