"""CasaCast NYC: FastAPI backend serving the trained pipeline + the static frontend.

Run from the project root:
    uvicorn webapp.server:app --port 8000      ->  http://localhost:8000
"""
import io
import json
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
from src.config import FIG_DIR, REPORTS_DIR, TRAIN_END  # noqa: E402
from src.features import FEATURE_GROUPS, LEAKAGE_AUDIT  # noqa: E402

STATIC = Path(__file__).parent / "static"
PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
ENS = "Ensemble (val-weighted)"
app = FastAPI(title="CasaCast NYC: property valuation")


def clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def pick_model(name):
    if name in (None, "", ENS):
        return ENS if inf.meta().get("ensemble_weights") else inf.meta()["best_model"]
    if name not in inf.model_names():
        raise HTTPException(400, f"Unknown model '{name}'")
    return name


class Valuation(BaseModel):
    bbl: int
    class_name: str | None = None
    gross_square_feet: float | None = None
    land_square_feet: float | None = None
    year_built: float | None = None
    valuation_month: str | None = None
    prev_price: float | None = None
    prev_year: int | None = None
    unit_floor: float | None = None
    penthouse: bool = False
    observed_price: float | None = None
    model: str | None = None


class WhatIf(BaseModel):
    base: Valuation
    feature: str
    models: list[str] | None = None


# ------------------------------------------------------------------ meta
@app.get("/api/meta")
def meta():
    m, b = inf.meta(), inf.benchmark().set_index("Model")
    months = inf.macro_by_month().index
    models = [{"name": n, "family": b.loc[n, "Family"], "rmsle": b.loc[n, "RMSLE"], "mdape": b.loc[n, "MdAPE_%"],
               "r2": b.loc[n, "R2_log"], "explain": b.loc[n, "Family"] in ("Tree", "Bagging") or
               n in ("XGBoost", "LightGBM", "CatBoost", "Gradient Boosting")}
              for n in b.sort_values("RMSLE").index if n in m["models"] or n == ENS]
    d = inf.data()
    return {"best_model": m["best_model"], "default_model": pick_model(None), "models": models,
            "ensemble_weights": m.get("ensemble_weights", {}), "classes": list(inf.PTYPE),
            "months": {"min": str(months.min()), "max": str(months.max())}, "train_end": TRAIN_END,
            "rows": m["rows"], "n_total": len(d), "n_features": len(m["features"]),
            "feature_groups": {g: len(c) for g, c in FEATURE_GROUPS.items()},
            "boroughs": sorted(d["borough_name"].unique().tolist())}


# ------------------------------------------------------------------ lot lookup
@app.get("/api/search")
def search(q: str):
    return inf.search(q)


@app.get("/api/nearest")
def nearest(lat: float, lon: float):
    return inf.nearest_lot(lat, lon)


@app.get("/api/lot/{bbl}")
def lot(bbl: int):
    try:
        return inf.lot_summary(inf.lot_by_bbl(bbl))
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.get("/api/featured")
def featured():
    """A few real example lots, one per borough and type, for quick starts."""
    lt, out = inf.lots(), []
    for boro, cls in [("Manhattan", "Co-op elevator"), ("Brooklyn", "2-family"), ("Queens", "1-family"),
                      ("Manhattan", "Condo elevator"), ("Bronx", "Co-op elevator"), ("Staten Island", "1-family")]:
        c = lt[(lt["borough_name"] == boro) & (lt["class_name"] == cls)]
        if len(c):
            out.append(inf.lot_summary(c.sample(1, random_state=7).iloc[0]))
    return out


# ------------------------------------------------------------------ valuation
def _inputs(v: Valuation) -> dict:
    return {"class_name": v.class_name, "gross_square_feet": v.gross_square_feet,
            "land_square_feet": v.land_square_feet, "year_built": v.year_built,
            "valuation_month": v.valuation_month, "prev_price": v.prev_price, "prev_year": v.prev_year,
            "unit_floor": v.unit_floor, "penthouse": v.penthouse}


@app.post("/api/predict")
def predict(v: Valuation):
    name = pick_model(v.model)
    try:
        X = inf.build_row(v.bbl, _inputs(v))
        preds = inf.predict_all(X)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(400, f"Could not value this property: {e}")
    pt = X["ptype"].iloc[0]
    cls = X["class_name"].iloc[0]
    p = preds[name]
    lo, hi = inf.residual_bands().get(name, {}).get(pt, [-0.3, 0.3])
    singles = {k: val for k, val in preds.items() if k != ENS}
    vals = np.array(list(singles.values()))
    # explanation: the chosen model if it is a tree model, otherwise the best tree model
    exp_model = name if name in inf.model_names() else inf.meta()["best_model"]
    exp = inf.explain(exp_model, X) or inf.explain(inf.meta()["best_model"], X)
    comps = inf.comparables(v.bbl, cls, v.gross_square_feet, v.valuation_month)
    verdict = None
    if v.observed_price:
        r = np.log(v.observed_price / p)
        verdict = {"observed": v.observed_price, "gap_pct": float((v.observed_price / p - 1) * 100),
                   "label": "possibly over-valued" if r > hi else "possibly under-valued" if r < lo else "within the normal range",
                   "z": "high" if r > hi else "low" if r < lo else "ok"}
    return {
        "model": name, "price": p, "low": p * np.exp(lo), "high": p * np.exp(hi), "ptype": pt, "class_name": cls,
        "lot": inf.lot_summary(inf.lot_by_bbl(v.bbl)),
        "price_per_sqft": p / v.gross_square_feet if (pt == "House" and v.gross_square_feet) else None,
        "all_models": [{"model": k, "price": val} for k, val in sorted(preds.items(), key=lambda kv: kv[1])],
        "consensus": float(np.exp(np.log(vals).mean())), "spread_pct": float(np.std(np.log(vals)) * 100),
        "explanation": exp, "explanation_model": exp_model,
        "comparables": records(comps), "comparables_median": float(comps["sale_price"].median()),
        "verdict": verdict, "valuation_month": str(X["sale_date"].iloc[0].to_period("M")),
    }


WHATIF = {
    "gross_square_feet": {"label": "Floor area (houses)", "grid": list(range(800, 4801, 200)), "unit": "sq ft"},
    "year_built": {"label": "Year built", "grid": list(range(1900, 2026, 5)), "unit": ""},
    "valuation_month": {"label": "Valuation date", "grid": [f"{y}-{m:02d}" for y in range(2016, 2026) for m in (1, 4, 7, 10)], "unit": ""},
    "unit_floor": {"label": "Apartment floor", "grid": list(range(1, 41)), "unit": ""},
    "prev_price": {"label": "Previous sale price (sold 2019)", "grid": list(range(200_000, 2_000_001, 100_000)), "unit": "$"},
}


@app.post("/api/whatif")
def whatif(req: WhatIf):
    if req.feature not in WHATIF:
        raise HTTPException(400, "Unsupported feature")
    names = [pick_model(m) for m in (req.models or [None])]
    grid = WHATIF[req.feature]["grid"]
    rows = []
    for g in grid:
        inp = _inputs(req.base)
        inp[req.feature] = g
        if req.feature == "prev_price":
            inp["prev_year"] = 2019
        rows.append(inf.build_row(req.base.bbl, inp))
    X = pd.concat(rows, ignore_index=True)
    P = inf.predict_frame(X, names)
    return {"feature": req.feature, "label": WHATIF[req.feature]["label"], "grid": grid,
            "curves": {n: P[n].tolist() for n in names}, "ptype": X["ptype"].iloc[0]}


@app.get("/api/whatif_features")
def whatif_features():
    return {k: {"label": v["label"], "unit": v["unit"]} for k, v in WHATIF.items()}


# ------------------------------------------------------------------ screener (brief objective)
@app.get("/api/screener")
def screener(borough: str = "", ptype: str = "", direction: str = "both", min_gap: float = 30, limit: int = 300):
    tp = inf.test_predictions()
    m = ENS if ENS in tp else inf.meta()["best_model"]
    d = tp.assign(pred=tp[m], gap=(tp["sale_price"] / tp[m] - 1) * 100)
    if borough:
        d = d[d["borough_name"] == borough]
    if ptype:
        d = d[d["ptype"] == ptype]
    lo_q, hi_q = np.quantile(np.log(tp["sale_price"] / tp[m]), [0.1, 0.9])
    stats = {"n": len(d), "share_over": float((np.log(d["sale_price"] / d["pred"]) > hi_q).mean() * 100),
             "share_under": float((np.log(d["sale_price"] / d["pred"]) < lo_q).mean() * 100),
             "median_abs_gap": float(d["gap"].abs().median()), "model": m}
    if direction == "over":
        d = d[d["gap"] >= min_gap]
    elif direction == "under":
        d = d[d["gap"] <= -min_gap * 0.5]
    else:
        d = d[(d["gap"] >= min_gap) | (d["gap"] <= -min_gap * 0.5)]
    d = d.reindex(d["gap"].abs().sort_values(ascending=False).index).head(limit)
    cols = ["sale_date", "borough_name", "neighborhood", "class_name", "sale_price", "pred", "gap",
            "latitude", "longitude", "gross_square_feet", "building_age", "is_repeat_sale"]
    return {"stats": stats, "rows": records(d[cols])}


# ------------------------------------------------------------------ models / market
@app.get("/api/benchmark")
def benchmark():
    b = inf.benchmark()
    b.columns = [c.replace("%", "pct") for c in b.columns]
    seg = pd.read_csv(REPORTS_DIR / "benchmark_segments.csv") if (REPORTS_DIR / "benchmark_segments.csv").exists() else pd.DataFrame()
    pareto = json.loads((REPORTS_DIR / "efficiency_pareto.json").read_text(encoding="utf-8")) if (REPORTS_DIR / "efficiency_pareto.json").exists() else []
    return {"rows": records(b), "segments": records(seg), "pareto": pareto, "weights": inf.meta().get("ensemble_weights", {})}


@app.get("/api/market")
def market():
    d = inf.data()
    recent = d[d["sale_date"] >= "2023-01-01"]
    nb = (recent.groupby(["neighborhood", "borough_name"])
          .agg(median_price=("sale_price", "median"), n=("sale_price", "size"),
               lat=("latitude", "median"), lon=("longitude", "median"))
          .reset_index().query("n >= 30").sort_values("median_price", ascending=False))
    pts = recent.sample(min(12_000, len(recent)), random_state=1)
    q = d.groupby([d["sale_date"].dt.to_period("Q").astype(str), "ptype"])["sale_price"].median().unstack()
    vol = d.groupby([d["sale_date"].dt.to_period("Q").astype(str), "ptype"]).size().unstack()
    boro = recent.groupby(["borough_name", "ptype"])["sale_price"].median().unstack()
    return {
        "summary": {"n": len(d), "recent": len(recent), "median": float(recent["sale_price"].median()),
                    "first": str(d["sale_date"].min().date()), "last": str(d["sale_date"].max().date())},
        "neighborhoods": records(nb),
        "points": {"lat": pts["latitude"].round(5).tolist(), "lon": pts["longitude"].round(5).tolist(),
                   "price": pts["sale_price"].tolist(), "ptype": pts["ptype"].tolist(),
                   "nb": pts["neighborhood"].tolist()},
        "quarterly": {"q": q.index.tolist(), **{c: q[c].round(0).tolist() for c in q}},
        "volume": {"q": vol.index.tolist(), **{c: vol[c].tolist() for c in vol}},
        "boro": {"borough": boro.index.tolist(), **{c: boro[c].round(0).tolist() for c in boro}},
    }


@app.get("/api/audit")
def audit():
    v = REPORTS_DIR / "dataset_validation.csv"
    return {"leakage": [{"group": a, "decision": b, "why": c} for a, b, c in LEAKAGE_AUDIT],
            "validation": records(pd.read_csv(v)) if v.exists() else [],
            "cleaning": records(pd.read_csv(REPORTS_DIR / "cleaning_log.csv"))}


# ------------------------------------------------------------------ insights
def md_to_html(text: str) -> str:
    html, in_list, table = [], 0, []

    def flush_table():
        if not table:
            return
        rows = [r for r in table if not re.fullmatch(r"\|[\s:|-]+\|", r)]
        cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
        h = "".join(f"<th>{c}</th>" for c in cells[0])
        body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in cells[1:])
        html.append(f"<div class='table-wrap'><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>")
        table.clear()

    for line in text.splitlines():
        s = line.strip()
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
        if s.startswith("|"):
            table.append(s); continue
        flush_table()
        if s.startswith("# "):
            continue
        if s.startswith("## "):
            while in_list:
                html.append("</ul>"); in_list -= 1
            html.append(f"<h4>{s[3:]}</h4>"); continue
        if s.startswith("- "):
            if not in_list:
                html.append("<ul>"); in_list = 1
            html.append(f"<li>{s[2:]}</li>")
        else:
            while in_list:
                html.append("</ul>"); in_list -= 1
            if s:
                html.append(f"<p>{s}</p>")
    flush_table()
    html += ["</ul>"] * in_list
    return "\n".join(html)


INSIGHTS = [
    ("data", "Dataset & cleaning", "eda_summary.md", "data_"),
    ("eda", "Exploratory analysis", None, "eda_"),
    ("benchmark", "Benchmark", None, "benchmark_"),
    ("ablation", "A · Feature ablation & PCA", "ablation_summary.md", "ablation_"),
    ("viz", "B · Data & prediction visualisation", "viz_summary.md", "viz_"),
    ("efficiency", "C · Efficiency", None, "efficiency_"),
    ("error", "E · Error analysis", "error_summary.md", "error_"),
    ("interpret", "F · Interpretability", "interpret_summary.md", "interp_"),
    ("impute", "Imputation comparison", "imputation_summary.md", "impute_"),
]


@app.get("/api/insights")
def insights():
    out = []
    for key, title, md, prefix in INSIGHTS:
        figs = sorted(p.stem for p in FIG_DIR.glob(f"{prefix}*.png"))
        html = md_to_html((REPORTS_DIR / md).read_text(encoding="utf-8")) if md and (REPORTS_DIR / md).exists() else ""
        if figs or html:
            out.append({"key": key, "title": title, "html": html, "figures": figs})
    return out


# ------------------------------------------------------------------ batch
BATCH_ALIASES = {"building_class_category": "class_name", "gross_sq_ft": "gross_square_feet",
                 "land_sq_ft": "land_square_feet", "sale_date": "valuation_month"}
CAT_CODE = {"01": "1-family", "02": "2-family", "03": "3-family", "04": "Class-1 condo", "09": "Co-op walkup",
            "10": "Co-op elevator", "12": "Condo walkup", "13": "Condo elevator", "15": "Condo 2-10 unit",
            "17": "Condo co-op"}


@app.get("/api/template.csv", response_class=PlainTextResponse)
def template():
    tp = inf.test_predictions().sample(8, random_state=3)
    d = inf.data().loc[tp.index] if set(tp.index) <= set(inf.data().index) else None
    lt = inf.data()
    rows = lt.loc[lt.index.isin(tp.index)] if d is not None else lt.sample(8, random_state=3)
    out = pd.DataFrame({"bbl": rows["bbl"], "class_name": rows["class_name"],
                        "gross_square_feet": rows["gross_square_feet"], "year_built": rows["year_built"],
                        "sale_date": rows["sale_date"].dt.strftime("%Y-%m-%d"), "sale_price": rows["sale_price"]})
    return PlainTextResponse(out.to_csv(index=False), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=casacast_template.csv"})


@app.post("/api/batch")
async def batch(file: UploadFile = File(...), models: str = Form("")):
    names = [pick_model(m) for m in models.split("|") if m] or [pick_model(None)]
    try:
        df = pd.read_csv(io.BytesIO(await file.read()), dtype=str)
    except Exception:
        raise HTTPException(400, "Could not read that file as CSV.")
    if df.empty or len(df) > 3000:
        raise HTTPException(400, "Upload between 1 and 3,000 rows.")
    df.columns = [re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_") for c in df.columns]
    df = df.rename(columns=BATCH_ALIASES)
    if "bbl" not in df and {"borough", "block", "lot"} <= set(df.columns):
        df["bbl"] = (pd.to_numeric(df["borough"]) * 1e9 + pd.to_numeric(df["block"]) * 1e4 + pd.to_numeric(df["lot"])).astype("Int64").astype(str)
    if "bbl" not in df:
        raise HTTPException(400, "Need a 'bbl' column, or 'borough', 'block' and 'lot' columns.")
    num = lambda c: pd.to_numeric(df[c].str.replace(",", "").str.replace("$", ""), errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
    rows, ok, errs = [], [], 0
    for i, r in df.iterrows():
        cls = str(r.get("class_name", "") or "")
        cls = CAT_CODE.get(cls.strip()[:2], cls) if cls[:2].isdigit() else cls
        inp = {"class_name": cls if cls in inf.PTYPE else None,
               "gross_square_feet": clean(num("gross_square_feet")[i]) or None,
               "year_built": clean(num("year_built")[i]) or None,
               "valuation_month": str(r["valuation_month"])[:7] if "valuation_month" in df and pd.notna(r["valuation_month"]) else None}
        try:
            rows.append(inf.build_row(int(float(r["bbl"])), inp)); ok.append(i)
        except Exception:
            errs += 1
    if not rows:
        raise HTTPException(400, "None of the rows matched a known NYC tax lot (BBL).")
    X = pd.concat(rows, ignore_index=True)
    P = inf.predict_frame(X, names)
    out = df.loc[ok].reset_index(drop=True)
    out["neighborhood"] = X["neighborhood"].values
    out["class_used"] = X["class_name"].values
    for n in names:
        out[f"pred_{n}"] = P[n].round(0).values
    metrics = None
    if "sale_price" in out:
        sp = pd.to_numeric(out["sale_price"].str.replace(",", "").str.replace("$", ""), errors="coerce")
        main = f"pred_{names[0]}"
        out["gap_pct"] = ((sp / out[main] - 1) * 100).round(1)
        metrics = {n: float(np.nanmedian(np.abs(out[f"pred_{n}"] - sp) / sp) * 100) for n in names}
    show = [c for c in ["bbl", "neighborhood", "class_used", "gross_square_feet", "year_built", "sale_price"] if c in out]
    show += [f"pred_{n}" for n in names] + (["gap_pct"] if "gap_pct" in out else [])
    return {"n": len(out), "failed": errs, "columns": show,
            "rows": [[clean(v) for v in r] for r in out[show].head(500).itertuples(index=False)],
            "mdape": metrics, "csv": out.to_csv(index=False)}


# ------------------------------------------------------------------ static
@app.get("/vendor/plotly.min.js")
def plotly_js():
    return FileResponse(PLOTLY_JS, media_type="application/javascript")


app.mount("/figures", StaticFiles(directory=FIG_DIR), name="figures")
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
