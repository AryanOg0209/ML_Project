"""Web app backend: FastAPI serving the trained ML pipeline + the static frontend.

Run from the project root:
    uvicorn webapp.server:app --port 8000
then open http://localhost:8000
"""
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, PlainTextResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from src import inference as inf  # noqa: E402
from src.artifacts import load_meta  # noqa: E402
from src.config import FIG_DIR, REPORTS_DIR  # noqa: E402

STATIC = Path(__file__).parent / "static"
PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

app = FastAPI(title="CasaCast — Real Estate Price Predictor")

LABELS = {
    "Neighborhood": {
        "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale", "BrkSide": "Brookside",
        "ClearCr": "Clear Creek", "CollgCr": "College Creek", "Crawfor": "Crawford", "Edwards": "Edwards",
        "Gilbert": "Gilbert", "Greens": "Greens", "GrnHill": "Green Hills", "IDOTRR": "Iowa DOT & Rail Road",
        "Landmrk": "Landmark", "MeadowV": "Meadow Village", "Mitchel": "Mitchell", "NAmes": "North Ames",
        "NoRidge": "Northridge", "NPkVill": "Northpark Villa", "NridgHt": "Northridge Heights",
        "NWAmes": "Northwest Ames", "OldTown": "Old Town", "SWISU": "South & West of ISU", "Sawyer": "Sawyer",
        "SawyerW": "Sawyer West", "Somerst": "Somerset", "StoneBr": "Stone Brook", "Timber": "Timberland",
        "Veenker": "Veenker"},
    "BldgType": {"1Fam": "Single-family detached", "2fmCon": "Two-family conversion", "Duplex": "Duplex",
                 "TwnhsE": "Townhouse (end unit)", "Twnhs": "Townhouse (inside unit)"},
    "HouseStyle": {"1Story": "One story", "1.5Fin": "1½ story (finished)", "1.5Unf": "1½ story (unfinished)",
                   "2Story": "Two story", "2.5Fin": "2½ story (finished)", "2.5Unf": "2½ story (unfinished)",
                   "SFoyer": "Split foyer", "SLvl": "Split level"},
    "SaleCondition": {"Normal": "Normal sale", "Abnorml": "Abnormal (foreclosure / short sale)",
                      "AdjLand": "Adjoining land purchase", "Alloca": "Allocation (linked properties)",
                      "Family": "Sale between family members", "Partial": "New construction (partial)"},
    "MSZoning": {"RL": "Residential – low density", "RM": "Residential – medium density",
                 "FV": "Floating village residential", "RH": "Residential – high density",
                 "C (all)": "Commercial", "A (agr)": "Agricultural", "I (all)": "Industrial"},
    "Foundation": {"PConc": "Poured concrete", "CBlock": "Cinder block", "BrkTil": "Brick & tile",
                   "Slab": "Slab", "Stone": "Stone", "Wood": "Wood"},
}

FRIENDLY = {
    "OverallQual": "Overall quality", "OverallCond": "Overall condition", "GrLivArea": "Living area",
    "TotalSF": "Total floor area", "QualxArea": "Quality × living area", "HouseAge": "House age",
    "RemodAge": "Years since remodel", "TotalBsmtSF": "Basement area", "1stFlrSF": "1st floor area",
    "2ndFlrSF": "2nd floor area", "BsmtFinSF1": "Finished basement", "LotArea": "Lot size",
    "GarageCars": "Garage capacity", "GarageArea": "Garage area", "KitchenQual": "Kitchen quality",
    "ExterQual": "Exterior quality", "BsmtQual": "Basement quality", "Neighborhood": "Neighbourhood",
    "YearBuilt": "Year built", "YearRemodAdd": "Year remodelled", "TotalBath": "Total bathrooms",
    "Fireplaces": "Fireplaces", "CentralAir": "Central air", "SaleCondition": "Sale condition",
    "MSZoning": "Zoning", "HeatingQC": "Heating quality", "FullBath": "Full bathrooms",
    "BldgType": "Building type", "Functional": "Home functionality", "LotFrontage": "Lot frontage",
    "BsmtExposure": "Basement exposure", "GarageFinish": "Garage finish", "MSSubClass": "Dwelling class",
    "FireplaceQu": "Fireplace quality", "BedroomAbvGr": "Bedrooms", "TotRmsAbvGrd": "Rooms above ground",
    "HouseStyle": "House style", "Condition1": "Nearby conditions", "OpenPorchSF": "Open porch",
    "WoodDeckSF": "Wood deck", "MasVnrArea": "Masonry veneer", "YrSold": "Year sold",
    "TotalPorchSF": "Total porch area", "HalfBath": "Half bathrooms", "Foundation": "Foundation",
    "ScreenPorch": "Screen porch", "BsmtFinType1": "Basement finish type", "Exterior1st": "Exterior covering",
    "LotShape": "Lot shape", "PavedDrive": "Paved driveway",
}

WHATIF_FEATURES = {
    "OverallQual": {"label": "Overall quality", "min": 1, "max": 10, "step": 1, "unit": "/10"},
    "GrLivArea": {"label": "Living area", "min": 600, "max": 4000, "step": 100, "unit": "sq ft"},
    "TotalBsmtSF": {"label": "Basement area", "min": 0, "max": 3000, "step": 100, "unit": "sq ft"},
    "YearBuilt": {"label": "Year built", "min": 1880, "max": 2010, "step": 5, "unit": ""},
    "OverallCond": {"label": "Overall condition", "min": 1, "max": 10, "step": 1, "unit": "/10"},
    "LotArea": {"label": "Lot size", "min": 2000, "max": 40000, "step": 2000, "unit": "sq ft"},
    "GarageCars": {"label": "Garage capacity", "min": 0, "max": 4, "step": 1, "unit": "cars"},
    "FullBath": {"label": "Full bathrooms", "min": 0, "max": 4, "step": 1, "unit": ""},
    "Fireplaces": {"label": "Fireplaces", "min": 0, "max": 3, "step": 1, "unit": ""},
}


class PredictRequest(BaseModel):
    house: dict = {}
    model: str | None = None


class WhatIfRequest(BaseModel):
    house: dict = {}
    feature: str
    models: list[str] | None = None


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _model_or_best(name):
    meta = load_meta()
    if name is None:
        return meta["best_model"]
    if name not in meta["models"]:
        raise HTTPException(400, f"Unknown model '{name}'")
    return name


# ------------------------------------------------------------------ API
@app.get("/api/meta")
def meta():
    m = load_meta()
    b = inf.benchmark().set_index("Model")
    options = {c: [{"value": v, "label": LABELS.get(c, {}).get(v, v)} for v in m["category_levels"][c]]
               for c in ["Neighborhood", "BldgType", "HouseStyle", "SaleCondition", "MSZoning", "Foundation"]}
    options["Neighborhood"].sort(key=lambda o: o["label"])
    models = [{"name": n, "family": b.loc[n, "Family"], "rmse": b.loc[n, "RMSE"], "r2": b.loc[n, "R2"],
               "mape": b.loc[n, "MAPE_%"], "supports_shap": n not in ("AdaBoost", "PCA + Ridge")}
              for n in b.sort_values("RMSE").index]
    return {"best_model": m["best_model"], "models": models, "defaults": m["ui_defaults"],
            "options": options, "whatif_features": WHATIF_FEATURES, "friendly": FRIENDLY,
            "train_rows": m["train_rows"], "test_rows": m["test_rows"]}


@app.post("/api/predict")
def predict(req: PredictRequest):
    model = _model_or_best(req.model)
    try:
        house = inf.make_house(req.house)
        preds = inf.predict_all(house)
    except Exception as e:  # bad input type etc.
        raise HTTPException(400, f"Could not predict: {e}")
    p = preds[model]
    lo, hi = inf.residual_bands()[model]
    vals = np.array(list(preds.values()))
    exp = inf.explain(model, house)
    comps = inf.comparables(house)
    return {
        "model": model, "price": p, "low": p * np.exp(lo), "high": p * np.exp(hi),
        "price_per_sqft": p / house["GrLivArea"], "living_area": house["GrLivArea"],
        "all_models": [{"model": k, "price": v} for k, v in sorted(preds.items(), key=lambda kv: kv[1])],
        "consensus": float(vals.mean()), "spread_pct": float(vals.std() / vals.mean() * 100),
        "explanation": None if exp is None else {
            "baseline": exp[1],
            "items": [{**it, "label": FRIENDLY.get(it["feature"], it["feature"])} for it in exp[0]]},
        "comparables": [{k: _clean(v) for k, v in r.items()} for r in comps.to_dict("records")],
        "comparables_median": float(comps["SalePrice"].median()),
        "neighborhood_label": LABELS["Neighborhood"].get(house["Neighborhood"], house["Neighborhood"]),
    }


@app.post("/api/whatif")
def whatif(req: WhatIfRequest):
    if req.feature not in WHATIF_FEATURES:
        raise HTTPException(400, "Unsupported feature")
    f = WHATIF_FEATURES[req.feature]
    grid = np.arange(f["min"], f["max"] + f["step"], f["step"]).tolist()
    names = [_model_or_best(m) for m in (req.models or [load_meta()["best_model"]])]
    try:
        house = inf.make_house(req.house)
        curves = inf.what_if(house, req.feature, grid, names)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e)) from e
    return {"feature": req.feature, "grid": grid, "curves": curves, "current": house.get(req.feature)}


@app.get("/api/benchmark")
def benchmark():
    b = inf.benchmark().rename(columns={"MAPE_%": "MAPE_"})
    return {"rows": [{k: _clean(v) for k, v in r.items()} for r in b.to_dict("records")]}


@app.get("/api/market")
def market():
    d = inf.dataset()
    d = d.assign(PricePerSqft=d.SalePrice / d.GrLivArea)
    g = d.groupby("Neighborhood").agg(median_price=("SalePrice", "median"), count=("SalePrice", "size"),
                                      price_per_sqft=("PricePerSqft", "median"),
                                      median_year=("YearBuilt", "median"), median_area=("GrLivArea", "median"),
                                      median_qual=("OverallQual", "median")).reset_index()
    g["label"] = g.Neighborhood.map(LABELS["Neighborhood"]).fillna(g.Neighborhood)
    g = g.sort_values("median_price", ascending=False)
    pts = d[["Neighborhood", "GrLivArea", "SalePrice", "OverallQual", "YearBuilt", "YrSold"]]
    yearly = d.groupby("YrSold").SalePrice.median()
    return {"neighborhoods": g.to_dict("records"), "points": pts.to_dict("list"),
            "summary": {"n": len(d), "median": float(d.SalePrice.median()), "mean": float(d.SalePrice.mean()),
                        "min": float(d.SalePrice.min()), "max": float(d.SalePrice.max()),
                        "ppsf": float(d.PricePerSqft.median())},
            "yearly": {"year": yearly.index.tolist(), "median": yearly.values.tolist()}}


def _md_to_html(text: str) -> str:
    html, in_list = [], 0
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip())
        s = line.strip()
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)
        if s.startswith("# "):
            continue  # page provides its own heading
        if s.startswith("- "):
            level = 2 if indent >= 2 else 1
            while in_list < level:
                html.append("<ul>"); in_list += 1
            while in_list > level:
                html.append("</ul>"); in_list -= 1
            html.append(f"<li>{s[2:]}</li>")
        else:
            while in_list:
                html.append("</ul>"); in_list -= 1
            if s:
                html.append(f"<p>{s}</p>")
    html += ["</ul>"] * in_list
    return "\n".join(html)


INSIGHTS = [
    ("eda", "Exploratory Data Analysis", "eda_summary.md",
     ["eda_target_distribution", "eda_missing_values", "eda_key_relationships", "eda_target_correlation",
      "eda_correlation_heatmap", "eda_feature_distributions", "eda_sale_condition"]),
    ("ablation", "A · Feature Ablation", "ablation_summary.md",
     ["ablation_drop_group", "ablation_single_group", "ablation_topk", "ablation_pca"]),
    ("viz", "B · Data & Prediction Visualisation", "viz_summary.md",
     ["viz_class_separation", "viz_pred_vs_actual", "viz_residuals", "viz_error_by_segment",
      "viz_residual_correlation"]),
    ("efficiency", "C · Model Efficiency", None,
     ["efficiency_tradeoff", "efficiency_bars", "decision_tree_structure"]),
    ("interpret", "F · Interpretability", "interpret_summary.md",
     ["interp_permutation_importance", "interp_shap_compare", "interp_shap_beeswarm",
      "interp_shap_waterfall_expensive", "interp_shap_waterfall_cheap", "interp_partial_dependence"]),
]


@app.get("/api/insights")
def insights():
    out = []
    for key, title, md, figs in INSIGHTS:
        html = _md_to_html((REPORTS_DIR / md).read_text(encoding="utf-8")) if md and (REPORTS_DIR / md).exists() else ""
        if key == "efficiency":
            html = ("<p>Training time is measured single-threaded on the full training set. Latency is the "
                    "median time to price one house through the full pipeline. Size is the compressed model "
                    "file. The Pareto-efficient models (no other model is both faster and more accurate) are "
                    "highlighted on the Models page.</p>")
        out.append({"key": key, "title": title, "html": html,
                    "figures": [f for f in figs if (FIG_DIR / f"{f}.png").exists()]})
    return out


@app.get("/api/template.csv", response_class=PlainTextResponse)
def template():
    t = inf.dataset().drop(columns=["SalePrice"]).sample(5, random_state=1)
    return PlainTextResponse(t.to_csv(index=False), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=ames_template.csv"})


@app.post("/api/batch")
async def batch(file: UploadFile = File(...), models: str = Form("")):
    names = [_model_or_best(m) for m in models.split("|") if m] or [load_meta()["best_model"]]
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "Could not read that file as CSV.")
    if df.empty:
        raise HTTPException(400, "The CSV has no rows.")
    if len(df) > 5000:
        raise HTTPException(400, "Please upload at most 5,000 rows.")
    try:
        out, missing = inf.predict_frame(df, names)
    except Exception as e:
        raise HTTPException(400, f"Could not predict on this file: {e}")
    pred_cols = [f"pred_{m}" for m in names]
    show = [c for c in ["Neighborhood", "GrLivArea", "OverallQual", "YearBuilt", "SalePrice"] if c in out]
    metrics = None
    if "SalePrice" in out and out.SalePrice.notna().any():
        metrics = {m: float(np.mean(np.abs(out[f"pred_{m}"] - out.SalePrice) / out.SalePrice) * 100) for m in names}
    preview = out[show + pred_cols].head(500)
    return {"n": len(out), "missing_filled": len(missing), "columns": show + pred_cols,
            "rows": [[_clean(v) for v in r] for r in preview.itertuples(index=False)],
            "mape": metrics, "csv": out.to_csv(index=False)}


# ------------------------------------------------------------------ static
@app.get("/vendor/plotly.min.js")
def plotly_js():
    return FileResponse(PLOTLY_JS, media_type="application/javascript")


app.mount("/figures", StaticFiles(directory=FIG_DIR), name="figures")
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
