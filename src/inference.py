"""Inference service for the web app.

A valuation request = a REAL tax lot (picked on the map / by address) + what the user says
about the property (class, floor area, year built, valuation month, optional previous sale).
We rebuild the exact 89-feature row the models were trained on:
  * lot / building / location / neighbourhood features  <- the lot's latest record
  * market levels (past sales)                          <- frozen at the end of the training period
  * macro + calendar                                    <- the chosen valuation month
  * property attributes                                 <- user input
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.config import MODELS_DIR, REPORTS_DIR, TRAIN_END
from src.features import CATEGORICAL, FEATURE_GROUPS, FEATURES, GROUP_OF, load_dataset

EARTH_M = 6_371_000
TAX_CLASS = {"1-family": "1", "2-family": "1", "3-family": "1", "Class-1 condo": "1"}
PTYPE = {"1-family": "House", "2-family": "House", "3-family": "House", "Class-1 condo": "Condo",
         "Co-op walkup": "Co-op", "Co-op elevator": "Co-op", "Condo walkup": "Condo",
         "Condo elevator": "Condo", "Condo 2-10 unit": "Condo", "Condo co-op": "Condo"}
UNITS = {"1-family": 1, "2-family": 2, "3-family": 3}
LOT_GROUPS = ["Building & lot (PLUTO)", "Location", "Neighbourhood (ACS + crime)"]
LOT_COLS = [c for g in LOT_GROUPS for c in FEATURE_GROUPS[g]] + ["neighborhood", "zip_code", "borough",
                                                                  "address", "bbl", "p_policeprct"]

FRIENDLY = {
    "gross_square_feet": "Floor area", "land_square_feet": "Land area", "building_age": "Building age",
    "year_built": "Year built", "lvl_nbhd_logprice": "Neighbourhood price level",
    "lvl_zip_logprice": "Zip-code price level", "lvl_boro_logprice": "Borough price level",
    "nbhd_house_logppsf": "Neighbourhood $/sq ft", "prev_sale_logprice": "Previous sale price",
    "years_since_prev_sale": "Years since previous sale", "dist_midtown_km": "Distance to Midtown",
    "dist_downtown_km": "Distance to Downtown", "dist_subway_m": "Distance to subway",
    "subway_within_800m": "Subway stations within 800 m", "acs_median_income": "Tract median income",
    "acs_median_home_value": "Tract median home value", "acs_median_rent": "Tract median rent",
    "acs_bachelor_plus": "Tract share with a degree", "acs_poverty_rate": "Tract poverty rate",
    "acs_owner_share": "Tract owner-occupancy", "class_name": "Property class", "ptype": "Property type",
    "bldg_avg_unit_sqft": "Avg unit size in building", "p_numfloors": "Floors in building",
    "p_unitsres": "Units in building", "p_bldgarea": "Building floor area", "p_lotarea": "Lot area",
    "latitude": "Latitude", "longitude": "Longitude", "borough_name": "Borough",
    "macro_nyxrsa": "NY house price index", "macro_mortgage30us": "Mortgage rate",
    "months_since_2016": "Sale date (trend)", "sale_year": "Sale year", "residential_units": "Residential units",
    "sqft_per_unit": "Floor area per unit", "tax_class_at_time_of_sale": "Tax class",
    "log_crime_prev_year": "Precinct crime (prev. year)", "acs_long_commute_share": "Tract long commutes",
    "zoning_family": "Zoning", "bldgclass_letter": "Building class", "p_builtfar": "Built FAR",
    "lot_coverage": "Lot coverage", "far_utilisation": "FAR utilisation", "bearing_from_midtown": "Direction from Midtown",
    "acs_median_year_built": "Tract median build year", "acs_pop_per_lot_area": "Tract density",
    "in_historic_district": "Historic district", "p_residfar": "Allowed residential FAR",
    "unit_floor": "Apartment floor", "unit_floor_share": "Floor (share of building height)",
    "is_penthouse": "Penthouse", "bldg_logprice": "Earlier sales in this building",
    "bldg_prior_sales": "Earlier sales in building (count)", "bldg_vs_nbhd": "Building vs neighbourhood level",
}


def friendly(f: str) -> str:
    return FRIENDLY.get(f, f.replace("p_", "").replace("acs_", "tract ").replace("_", " ").capitalize())


# ------------------------------------------------------------------ cached artefacts
@lru_cache(maxsize=1)
def meta() -> dict:
    return json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def models() -> dict:
    return {n: joblib.load(MODELS_DIR / f) for n, f in meta()["models"].items()}


@lru_cache(maxsize=1)
def benchmark() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "benchmark.csv")


@lru_cache(maxsize=1)
def data() -> pd.DataFrame:
    return load_dataset()


@lru_cache(maxsize=1)
def test_predictions() -> pd.DataFrame:
    return pd.read_parquet(REPORTS_DIR / "test_predictions.parquet")


@lru_cache(maxsize=1)
def lots() -> pd.DataFrame:
    """Latest record of every tax lot that ever sold."""
    d = data().sort_values("sale_date")
    lt = d.drop_duplicates("bbl", keep="last")[LOT_COLS + ["class_name", "year_built", "sale_date"]]
    return lt.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def lot_tree() -> BallTree:
    return BallTree(np.radians(lots()[["latitude", "longitude"]].values), metric="haversine")


@lru_cache(maxsize=1)
def frozen_levels() -> dict:
    """Market-level features as the model sees them for any date after the training period."""
    d = data()
    after = d[d["sale_date"].dt.to_period("M") > pd.Period(TRAIN_END, "M")]
    pick = lambda keys, cols: after.groupby(keys)[cols].first()
    return {
        "nbhd": pick(["neighborhood", "ptype"], ["lvl_nbhd_logprice", "lvl_nbhd_count"]),
        "zip": pick(["zip_code", "ptype"], ["lvl_zip_logprice", "lvl_zip_count"]),
        "boro": pick(["borough", "ptype"], ["lvl_boro_logprice"]),
        "ppsf": pick(["neighborhood"], ["nbhd_house_logppsf"]),
    }


@lru_cache(maxsize=1)
def building_levels() -> pd.DataFrame:
    """Same-building price level as the model sees it after the training period:
    mean log price of training-period sales per (BBL, property type)."""
    d = data()
    tr = d[d["sale_date"].dt.to_period("M") <= pd.Period(TRAIN_END, "M")]
    return tr.groupby(["bbl", "ptype"])["logp"].agg(["mean", "count"])


@lru_cache(maxsize=1)
def macro_by_month() -> pd.DataFrame:
    d = data()
    cols = [c for c in FEATURES if c.startswith("macro_")]
    return d.groupby(d["sale_date"].dt.to_period("M"))[cols].first()


@lru_cache(maxsize=1)
def crime_lut() -> pd.Series:
    d = data()
    return d.groupby(["p_policeprct", "sale_year"])["log_crime_prev_year"].first()


@lru_cache(maxsize=1)
def residual_bands() -> dict:
    """10th / 90th percentile of log(actual / predicted) on the TEST period, per model and
    property type: an empirical 80% interval."""
    tp = test_predictions()
    out = {}
    for m in meta()["models"].keys() | {"Ensemble (val-weighted)"}:
        if m not in tp:
            continue
        r = np.log(tp["sale_price"] / tp[m])
        out[m] = {pt: np.quantile(r[tp["ptype"] == pt], [0.1, 0.9]).tolist() for pt in tp["ptype"].unique()}
    return out


def model_names() -> list[str]:
    return list(meta()["models"].keys())


# ------------------------------------------------------------------ lot lookup
def nearest_lot(lat: float, lon: float) -> dict:
    d, i = lot_tree().query(np.radians([[lat, lon]]), k=1)
    r = lots().iloc[int(i[0, 0])]
    return lot_summary(r, dist_m=float(d[0, 0] * EARTH_M))


def lot_by_bbl(bbl: int) -> pd.Series:
    lt = lots()
    hit = lt[lt["bbl"] == int(bbl)]
    if hit.empty:
        raise KeyError(f"BBL {bbl} not found")
    return hit.iloc[0]


def search(q: str, limit: int = 12) -> list[dict]:
    q = " ".join(q.upper().split())
    if len(q) < 3:
        return []
    lt = lots()
    addr = lt["address"].str.upper().str.replace(r"\s+", " ", regex=True)
    hit = lt[addr.str.contains(q, regex=False, na=False)].head(limit)
    return [lot_summary(r) for _, r in hit.iterrows()]


def lot_summary(r: pd.Series, dist_m: float | None = None) -> dict:
    ok = lambda v: None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.number)) else v)
    return {"bbl": int(r["bbl"]), "address": str(r["address"]).title(), "neighborhood": r["neighborhood"],
            "borough": r["borough_name"], "zip": ok(r["zip_code"]), "lat": ok(r["latitude"]),
            "lon": ok(r["longitude"]), "class_name": r["class_name"], "year_built": ok(r["year_built"]),
            "floors": ok(r["p_numfloors"]), "units_in_building": ok(r["p_unitsres"]),
            "lot_area": ok(r["p_lotarea"]), "bldg_area": ok(r["p_bldgarea"]),
            "avg_unit_sqft": ok(r["bldg_avg_unit_sqft"]), "dist_subway_m": ok(r["dist_subway_m"]),
            "dist_midtown_km": ok(r["dist_midtown_km"]), "median_income": ok(r["acs_median_income"]),
            "historic": bool(r["in_historic_district"]), "snap_m": dist_m}


# ------------------------------------------------------------------ feature row
def build_row(bbl: int, inp: dict) -> pd.DataFrame:
    """inp keys: class_name, gross_square_feet, land_square_feet, year_built, valuation_month
    ('YYYY-MM'), prev_price, prev_year, residential_units, unit_floor, penthouse."""
    lot = lot_by_bbl(bbl)
    row = {c: lot[c] for c in LOT_COLS}
    cls = inp.get("class_name") or lot["class_name"]
    pt = PTYPE[cls]
    row.update(class_name=cls, ptype=pt, tax_class_at_time_of_sale=TAX_CLASS.get(cls, "2"))
    month = pd.Period(inp.get("valuation_month") or str(macro_by_month().index.max()), "M")
    month = min(max(month, macro_by_month().index.min()), macro_by_month().index.max())
    yr = month.year
    row.update(sale_year=yr, sale_month=month.month, sale_quarter=month.quarter,
               months_since_2016=(yr - 2016) * 12 + month.month - 1,
               covid_period=int(pd.Period("2020-03", "M") <= month < pd.Period("2021-07", "M")))
    row.update(macro_by_month().loc[month].to_dict())

    yb = inp.get("year_built") or lot["year_built"]
    row["year_built"] = yb
    row["building_age"] = max(yr - yb, 0) if pd.notna(yb) else np.nan
    row["years_since_alteration"] = np.nan
    row["was_altered"] = 0
    if pt == "House":
        units = int(inp.get("residential_units") or UNITS.get(cls, 1))
        gsf = inp.get("gross_square_feet")
        lsf = inp.get("land_square_feet") or lot["p_lotarea"]
        row.update(residential_units=units, commercial_units=0, total_units=units,
                   gross_square_feet=gsf, land_square_feet=lsf,
                   sqft_per_unit=(gsf / units) if gsf else np.nan, gross_sqft_missing=int(not gsf))
        row.update(unit_floor=np.nan, unit_floor_share=np.nan, is_penthouse=0)
    else:  # the registry never records unit size for apartments, mirror that exactly
        row.update(residential_units=1, commercial_units=0, total_units=1, gross_square_feet=np.nan,
                   land_square_feet=np.nan, sqft_per_unit=np.nan, gross_sqft_missing=1)
        top = lot["p_numfloors"]
        fl = inp.get("unit_floor")
        ph = bool(inp.get("penthouse"))
        if ph and pd.notna(top):
            fl = top
        if fl is not None and pd.notna(top):
            fl = min(float(fl), float(top))
        row.update(unit_floor=fl if fl is not None else np.nan,
                   unit_floor_share=(fl / top) if (fl is not None and pd.notna(top) and top > 0) else np.nan,
                   is_penthouse=int(ph))

    lv = frozen_levels()
    get = lambda tbl, key, col: tbl[col].get(key, np.nan) if key in tbl.index else np.nan
    row["lvl_boro_logprice"] = get(lv["boro"], (lot["borough"], pt), "lvl_boro_logprice")
    row["lvl_nbhd_logprice"] = get(lv["nbhd"], (lot["neighborhood"], pt), "lvl_nbhd_logprice")
    row["lvl_nbhd_count"] = get(lv["nbhd"], (lot["neighborhood"], pt), "lvl_nbhd_count")
    row["lvl_zip_logprice"] = get(lv["zip"], (lot["zip_code"], pt), "lvl_zip_logprice")
    row["lvl_zip_count"] = get(lv["zip"], (lot["zip_code"], pt), "lvl_zip_count")
    row["nbhd_house_logppsf"] = get(lv["ppsf"], lot["neighborhood"], "nbhd_house_logppsf")
    for k in ("lvl_nbhd_logprice", "lvl_zip_logprice"):
        if pd.isna(row[k]):
            row[k] = row["lvl_boro_logprice"]
    bl = building_levels()
    key = (int(bbl), pt)
    if key in bl.index:
        row.update(bldg_logprice=float(bl.loc[key, "mean"]), bldg_prior_sales=float(bl.loc[key, "count"]))
    else:
        row.update(bldg_logprice=np.nan, bldg_prior_sales=0.0)
    row["bldg_vs_nbhd"] = row["bldg_logprice"] - row["lvl_nbhd_logprice"]
    row["log_crime_prev_year"] = crime_lut().get((lot["p_policeprct"], yr), lot["log_crime_prev_year"])

    pp, py = inp.get("prev_price"), inp.get("prev_year")
    if pp and py and int(py) <= int(TRAIN_END[:4]):   # same rule as training: only pre-cutoff sales
        row.update(prev_sale_logprice=np.log(float(pp)), years_since_prev_sale=yr - int(py) + 0.5,
                   n_prior_sales=1, is_repeat_sale=1)
    else:
        row.update(prev_sale_logprice=np.nan, years_since_prev_sale=np.nan, n_prior_sales=0, is_repeat_sale=0)

    df = pd.DataFrame([row])
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).replace({"nan": "NA", "None": "NA"})
    df["sale_date"] = month.to_timestamp()
    df["sale_price"] = np.nan
    df["unit_key"] = ""
    return df


def predict_all(X: pd.DataFrame) -> dict:
    out = {n: float(np.exp(m.predict(X)[0])) for n, m in models().items()}
    w = meta().get("ensemble_weights", {})
    if w:
        out["Ensemble (val-weighted)"] = float(np.exp(sum(np.log(out[n]) * wi for n, wi in w.items())))
    return out


def predict_frame(X: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=X.index)
    logs = {}
    ens = "Ensemble (val-weighted)"
    needed = (set(names) - {ens}) | (set(meta().get("ensemble_weights", {})) if ens in names else set())
    for n in needed:
        logs[n] = models()[n].predict(X)
    for n in names:
        if n == "Ensemble (val-weighted)":
            out[n] = np.exp(sum(logs[m] * w for m, w in meta()["ensemble_weights"].items()))
        else:
            out[n] = np.exp(logs[n])
    return out


# ------------------------------------------------------------------ explanation
@lru_cache(maxsize=None)
def _explainer(name):
    import shap
    return shap.TreeExplainer(models()[name].named_steps["model"])


def explain(name: str, X: pd.DataFrame, top: int = 10):
    """Per-feature SHAP contributions (aggregated over one-hot columns) as % price effects."""
    pipe = models()[name]
    if "pca" in pipe.named_steps or name in ("AdaBoost",) or "prep" not in pipe.named_steps:
        return None
    prep, mdl = pipe.named_steps["prep"], pipe.named_steps["model"]
    Z = prep.transform(X)
    if hasattr(mdl, "coef_"):
        contrib = np.ravel(mdl.coef_) * (Z[0] - 0)   # standardised inputs: contribution vs the average
        base = float(mdl.intercept_)
    else:
        sv = _explainer(name)(Z)
        contrib, base = np.ravel(sv.values[0]), float(np.ravel(sv.base_values)[0])
    names = prep.get_feature_names_out()
    cats = sorted(CATEGORICAL, key=len, reverse=True)
    orig = []
    for n in names:
        if n.startswith("missingindicator_"):
            orig.append(n.replace("missingindicator_", ""))
        else:
            orig.append(next((c for c in cats if n.startswith(c + "_")), n))
    s = pd.Series(contrib, index=orig).groupby(level=0).sum()
    s = s.reindex(s.abs().sort_values(ascending=False).index)
    head, rest = s.head(top), s.iloc[top:].sum()
    items = [{"feature": f, "label": friendly(f), "group": GROUP_OF.get(f, ""),
              "value": _show(X.iloc[0].get(f)), "pct": float((np.exp(v) - 1) * 100)} for f, v in head.items()]
    items.append({"feature": "other", "label": f"{len(s) - top} other features", "group": "", "value": "",
                  "pct": float((np.exp(rest) - 1) * 100)})
    groups = pd.Series(contrib, index=[GROUP_OF.get(o, "Other") for o in orig]).groupby(level=0).sum()
    return {"baseline": float(np.exp(base)), "items": items,
            "groups": [{"group": g, "pct": float((np.exp(v) - 1) * 100)} for g, v in
                       groups.reindex(groups.abs().sort_values(ascending=False).index).items()]}


def _show(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "not recorded"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}"
    return str(v)


# ------------------------------------------------------------------ comparables
def comparables(bbl: int, cls: str, gsf: float | None, month: str | None, k: int = 8) -> pd.DataFrame:
    lot = lot_by_bbl(bbl)
    d = data()
    pt = PTYPE[cls]
    end = pd.Period(month, "M").to_timestamp() if month else d["sale_date"].max()
    cand = d[(d["ptype"] == pt) & (d["sale_date"] <= end) & (d["sale_date"] > end - pd.DateOffset(years=3))]
    tree = BallTree(np.radians(cand[["latitude", "longitude"]].values), metric="haversine")
    dist, idx = tree.query(np.radians([[lot["latitude"], lot["longitude"]]]), k=min(150, len(cand)))
    c = cand.iloc[idx[0]].copy()
    c["dist_m"] = dist[0] * EARTH_M
    score = c["dist_m"] / 400 + (c["class_name"] != cls) * 1.5
    if pt == "House" and gsf:
        score += (np.log(c["gross_square_feet"].fillna(gsf) / gsf)).abs() * 4
    c = c.loc[score.nsmallest(k).index]
    return c[["address", "unit", "class_name", "sale_date", "sale_price", "gross_square_feet", "year_built",
              "latitude", "longitude", "dist_m"]]
