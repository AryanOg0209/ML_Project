"""Real Estate Price Prediction — interactive UI.

Run from the project root:  streamlit run app/streamlit_app.py
Requires `python -m src.train` to have been run (models/ + reports/ populated).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.artifacts import load_meta, load_model, raw_partial_dependence  # noqa: E402
from src.config import FIG_DIR, REPORTS_DIR  # noqa: E402
from src.data import _clean_name, featurize, load_raw, remove_outliers  # noqa: E402

st.set_page_config(page_title="Ames Real Estate Price Predictor", page_icon="🏠", layout="wide")


# ------------------------------------------------------------------ cached loaders
@st.cache_resource
def models():
    meta = load_meta()
    return {name: load_model(name) for name in meta["models"]}


@st.cache_data
def raw_data():
    return remove_outliers(load_raw())


@st.cache_data
def benchmark():
    return pd.read_csv(REPORTS_DIR / "benchmark.csv")


@st.cache_data
def residual_bands():
    """Per-model 10th/90th percentile of log(actual/pred) on the TEST set, giving an 80% band."""
    p = pd.read_csv(REPORTS_DIR / "test_predictions.csv", index_col=0)
    return {m: np.percentile(np.log(p["y_true"] / p[m]), [10, 90]) for m in p.columns if m != "y_true"}


meta = load_meta()
MODELS = models()
BEST = meta["best_model"]
D = meta["ui_defaults"]
LV = meta["category_levels"]
QUAL = ["Ex", "Gd", "TA", "Fa", "Po"]
QUAL_LABEL = {"Ex": "Excellent", "Gd": "Good", "TA": "Typical", "Fa": "Fair", "Po": "Poor", "None": "None"}


def predict_all(row: pd.DataFrame) -> dict:
    X = featurize(row)
    return {m: float(np.expm1(p.predict(X))[0]) for m, p in MODELS.items()}


def make_consistent(r: dict) -> dict:
    """Keep dependent raw fields coherent with what the user typed."""
    r["GrLivArea"] = r["1stFlrSF"] + r["2ndFlrSF"] + r.get("LowQualFinSF", 0)
    if r["TotalBsmtSF"] <= 0:
        r.update(TotalBsmtSF=0, BsmtFinSF1=0, BsmtFinSF2=0, BsmtUnfSF=0, BsmtFullBath=0, BsmtHalfBath=0)
        for c in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]:
            r[c] = "None"
    else:
        r["BsmtFinSF1"] = min(r["BsmtFinSF1"], r["TotalBsmtSF"])
        r["BsmtFinSF2"] = 0
        r["BsmtUnfSF"] = r["TotalBsmtSF"] - r["BsmtFinSF1"]
        if r["BsmtQual"] == "None":
            r["BsmtQual"] = "TA"
    if r["GarageCars"] <= 0:
        r.update(GarageCars=0, GarageArea=0)
        for c in ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]:
            r[c] = "None"
    elif r["GarageType"] == "None":
        r["GarageType"], r["GarageFinish"], r["GarageQual"], r["GarageCond"] = "Attchd", "Unf", "TA", "TA"
    if r["Fireplaces"] == 0:
        r["FireplaceQu"] = "None"
    elif r["FireplaceQu"] == "None":
        r["FireplaceQu"] = "TA"
    r["YearRemodAdd"] = max(r["YearRemodAdd"], r["YearBuilt"])
    return r


def local_shap(model_name: str, row: pd.DataFrame):
    """Per-feature contribution for one house, aggregated back to original features."""
    import shap
    pipe = MODELS[model_name]
    prep, mdl = pipe.named_steps["prep"], pipe.named_steps["model"]
    if "pca" in pipe.named_steps or model_name == "AdaBoost":
        return None
    Z = prep.transform(featurize(row))
    if model_name.startswith("Ridge"):
        bg = prep.transform(featurize(raw_data().sample(200, random_state=0)))
        sv = shap.LinearExplainer(mdl, bg)(Z)
    else:
        sv = shap.TreeExplainer(mdl)(Z)
    names = prep.get_feature_names_out()
    cat = sorted(meta["cat_cols"], key=len, reverse=True)
    orig = [n if n in meta["num_cols"] else next((c for c in cat if n.startswith(c + "_")), n) for n in names]
    s = pd.Series(sv.values[0], index=orig).groupby(level=0).sum()
    return s, float(np.ravel(sv.base_values)[0])


def money(v):
    return f"${v:,.0f}"


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🏠 Ames Price Predictor")
page = st.sidebar.radio("Navigate", ["Price Estimator", "What-If Analysis", "Model Benchmark",
                                     "Analysis Reports", "Batch Prediction", "Data Explorer"])
model_choice = st.sidebar.selectbox("Model used for predictions", list(MODELS),
                                    index=list(MODELS).index(BEST))
b = benchmark().set_index("Model")
st.sidebar.caption(f"**{model_choice}**: test RMSE {money(b.loc[model_choice, 'RMSE'])}, "
                   f"R² {b.loc[model_choice, 'R2']:.3f}, MAPE {b.loc[model_choice, 'MAPE_%']:.1f}%")
st.sidebar.markdown("---")
st.sidebar.caption("Dataset: Ames Housing (De Cock, 2011), 2,925 sales from 2006 to 2010, Ames, Iowa. "
                   "Prices are in 2006–2010 USD.")


def opt(col, label=None, fmt=None, key=None):
    levels = LV.get(col, [])
    if D[col] not in levels:
        levels = [D[col]] + levels
    return st.selectbox(label or col, levels, index=levels.index(D[col]), format_func=fmt or str,
                        key=key or col)


def qual(col, label, allow_none=False):
    levels = QUAL + (["None"] if allow_none else [])
    d = D[col] if D[col] in levels else "TA"
    return st.selectbox(label, levels, index=levels.index(d), format_func=lambda x: QUAL_LABEL[x], key=col)


# ------------------------------------------------------------------ Price estimator
def house_form() -> pd.DataFrame:
    r = dict(D)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**📍 Location & type**")
        r["Neighborhood"] = opt("Neighborhood")
        r["MSZoning"] = opt("MSZoning", "Zoning")
        r["BldgType"] = opt("BldgType", "Building type")
        r["HouseStyle"] = opt("HouseStyle", "House style")
        r["SaleCondition"] = opt("SaleCondition", "Sale condition")
    with c2:
        st.markdown("**📐 Size**")
        r["1stFlrSF"] = st.number_input("1st floor area (sq ft)", 300, 5000, int(D["1stFlrSF"]), 50)
        r["2ndFlrSF"] = st.number_input("2nd floor area (sq ft)", 0, 3000, int(D["2ndFlrSF"]), 50)
        r["TotalBsmtSF"] = st.number_input("Basement area (sq ft)", 0, 5000, int(D["TotalBsmtSF"]), 50)
        r["LotArea"] = st.number_input("Lot area (sq ft)", 1000, 100000, int(D["LotArea"]), 500)
        r["GarageCars"] = st.slider("Garage capacity (cars)", 0, 4, int(D["GarageCars"]))
        r["GarageArea"] = r["GarageCars"] * 260.0
    with c3:
        st.markdown("**⭐ Quality**")
        r["OverallQual"] = st.slider("Overall quality (1–10)", 1, 10, int(D["OverallQual"]))
        r["OverallCond"] = st.slider("Overall condition (1–10)", 1, 10, int(D["OverallCond"]))
        r["ExterQual"] = qual("ExterQual", "Exterior quality")
        r["KitchenQual"] = qual("KitchenQual", "Kitchen quality")
        r["BsmtQual"] = qual("BsmtQual", "Basement height/quality", allow_none=True)
        r["HeatingQC"] = qual("HeatingQC", "Heating quality")
    with c4:
        st.markdown("**🛠️ Age & amenities**")
        r["YearBuilt"] = st.number_input("Year built", 1872, 2010, int(D["YearBuilt"]))
        r["YearRemodAdd"] = st.number_input("Year remodelled", 1950, 2010, max(int(D["YearRemodAdd"]), 1950))
        r["YrSold"] = st.selectbox("Year sold", [2006, 2007, 2008, 2009, 2010], index=2)
        bb1, bb2 = st.columns(2)
        r["FullBath"] = bb1.number_input("Full baths", 0, 4, int(D["FullBath"]))
        r["HalfBath"] = bb2.number_input("Half baths", 0, 2, int(D["HalfBath"]))
        r["BedroomAbvGr"] = bb1.number_input("Bedrooms", 0, 8, int(D["BedroomAbvGr"]))
        r["Fireplaces"] = bb2.number_input("Fireplaces", 0, 3, int(D["Fireplaces"]))
        r["TotRmsAbvGrd"] = max(int(D["TotRmsAbvGrd"]), r["BedroomAbvGr"] + 2)
        r["CentralAir"] = "Y" if st.checkbox("Central air", value=D["CentralAir"] == "Y") else "N"
    r = make_consistent(r)
    st.session_state["house"] = r
    return pd.DataFrame([r])


if page == "Price Estimator":
    st.title("Estimate a house's sale price")
    st.caption("Set the main attributes. Every other attribute (about 60 more) defaults to the typical value "
               "in the training data. The prediction runs through the full trained pipeline: "
               "feature engineering, preprocessing, then the model.")
    with st.container(border=True):
        row = house_form()
    preds = predict_all(row)
    p = preds[model_choice]
    lo, hi = residual_bands()[model_choice]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Predicted price ({model_choice})", money(p))
    m2.metric("80% range (from test-set errors)", f"{money(p*np.exp(lo))} – {money(p*np.exp(hi))}")
    m3.metric("Average of all 9 models", money(np.mean(list(preds.values()))),
              f"{np.std(list(preds.values()))/np.mean(list(preds.values()))*100:.1f}% spread",
              delta_color="off")
    m4.metric("Price per sq ft (living area)", f"${p / row['GrLivArea'].iloc[0]:,.0f}")

    left, right = st.columns([1, 1.2])
    with left:
        st.subheader("All models on this house")
        dfp = pd.DataFrame({"Model": list(preds), "Price": list(preds.values())}).sort_values("Price")
        fig = px.bar(dfp, x="Price", y="Model", orientation="h", text=dfp["Price"].map(money),
                     color=dfp["Model"] == model_choice, color_discrete_map={True: "#2a6fdb", False: "#a9b8cc"})
        fig.update_layout(showlegend=False, height=380, margin=dict(l=0, r=10, t=10, b=0), xaxis_title="")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Why this price? (SHAP explanation)")
        res = local_shap(model_choice, row)
        if res is None:
            st.info("SHAP explanations are available for Ridge and the tree models. AdaBoost and PCA+Ridge "
                    "aren't supported here. Pick another model in the sidebar.")
        else:
            s, base = res
            top = s.reindex(s.abs().sort_values(ascending=False).index).head(12)[::-1]
            pct = (np.exp(top) - 1) * 100
            fig = go.Figure(go.Bar(x=pct, y=top.index, orientation="h",
                                   marker_color=["#3aa57a" if v > 0 else "#c4455a" for v in pct],
                                   text=[f"{v:+.1f}%" for v in pct], textposition="outside"))
            fig.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0),
                              xaxis_title=f"effect on price vs the average house (baseline {money(np.expm1(base))})")
            st.plotly_chart(fig, width="stretch")

    st.subheader("Comparable sales in the dataset")
    data = raw_data()
    r0 = row.iloc[0]
    cand = data[data["Neighborhood"] == r0["Neighborhood"]].copy()
    if len(cand) < 5:
        cand = data.copy()
    dist = (((cand["GrLivArea"] - r0["GrLivArea"]) / 500) ** 2 + ((cand["OverallQual"] - r0["OverallQual"])) ** 2
            + ((cand["YearBuilt"] - r0["YearBuilt"]) / 15) ** 2)
    comps = cand.loc[dist.nsmallest(6).index, ["Neighborhood", "GrLivArea", "TotalBsmtSF", "OverallQual",
                                               "YearBuilt", "GarageCars", "FullBath", "YrSold", "SalePrice"]]
    st.dataframe(comps.style.format({"SalePrice": "${:,.0f}"}), width="stretch", hide_index=True)
    st.caption(f"Median of these comparables: {money(comps['SalePrice'].median())}, "
               f"vs the model's {money(p)}.")

# ------------------------------------------------------------------ What-if
elif page == "What-If Analysis":
    st.title("What-if analysis")
    st.caption("Change one attribute of the house from the Price Estimator page and watch every model's "
               "predicted price respond. Engineered features (TotalSF, HouseAge, ...) are recomputed each time.")
    house = st.session_state.get("house", make_consistent(dict(D)))
    feats = {"OverallQual": (1, 10, 1), "GrLivArea": (500, 4000, 100), "1stFlrSF": (400, 3000, 100),
             "TotalBsmtSF": (0, 3000, 100), "YearBuilt": (1880, 2010, 5), "OverallCond": (1, 10, 1),
             "LotArea": (2000, 40000, 1000), "GarageCars": (0, 4, 1), "Fireplaces": (0, 3, 1),
             "FullBath": (0, 4, 1)}
    f = st.selectbox("Attribute to vary", list(feats))
    lo, hi, step = feats[f]
    grid = np.arange(lo, hi + step, step)
    chosen = st.multiselect("Models", list(MODELS), default=[BEST, "Random Forest", "Ridge (baseline)",
                                                             "Decision Tree"])
    base = pd.DataFrame([house])
    rows = []
    for m in chosen:
        if f == "GrLivArea":  # vary living area through the floors, keeping 1st/2nd ratio
            ratio = house["2ndFlrSF"] / max(house["GrLivArea"], 1)
            curves = []
            for v in grid:
                r = dict(house); r["1stFlrSF"] = v * (1 - ratio); r["2ndFlrSF"] = v * ratio
                curves.append(float(np.expm1(MODELS[m].predict(featurize(pd.DataFrame([make_consistent(r)]))))[0]))
            vals = np.array(curves)
        else:
            vals = raw_partial_dependence(MODELS[m], base, f, grid)[:, 0]
        rows += [{"Model": m, f: g, "Predicted price": v} for g, v in zip(grid, vals)]
    if rows:
        dfw = pd.DataFrame(rows)
        fig = px.line(dfw, x=f, y="Predicted price", color="Model", markers=True)
        cur = house.get(f, None)
        if cur is not None:
            fig.add_vline(x=cur, line_dash="dot", annotation_text="current house")
        fig.update_layout(height=480, yaxis_tickprefix="$", yaxis_tickformat=",.0f")
        st.plotly_chart(fig, width="stretch")
        piv = dfw.pivot(index=f, columns="Model", values="Predicted price")
        st.markdown(f"**Change in price from {f}={grid[0]} to {f}={grid[-1]}:** " +
                    " · ".join(f"{m}: {money(piv[m].iloc[-1] - piv[m].iloc[0])}" for m in piv.columns))
        st.caption("Tree models give step-shaped curves and flatten outside the training range (they can't "
                   "extrapolate). Ridge gives smooth curves in log-price space.")

# ------------------------------------------------------------------ Benchmark
elif page == "Model Benchmark":
    st.title("Model benchmark")
    bench = benchmark()
    st.caption(f"Trained on {meta['train_rows']} houses and evaluated on {meta['test_rows']} held-out "
               "houses. Hyperparameters were tuned with 5-fold RandomizedSearchCV on the training set only.")
    c1, c2, c3 = st.columns(3)
    top = bench.iloc[0]
    c1.metric("Best model", top["Model"])
    c2.metric("Best test RMSE", money(top["RMSE"]))
    c3.metric("Best test R²", f"{top['R2']:.3f}")
    show = bench[["Model", "Family", "CV_RMSLE", "CV_RMSLE_std", "RMSE", "MAE", "MAPE_%", "R2", "RMSLE",
                  "Train_time_s", "Latency_ms_per_row", "Size_KB", "Complexity"]]
    st.dataframe(show.style.format({"CV_RMSLE": "{:.4f}", "CV_RMSLE_std": "{:.4f}", "RMSE": "${:,.0f}",
                                    "MAE": "${:,.0f}", "MAPE_%": "{:.2f}", "R2": "{:.4f}", "RMSLE": "{:.4f}",
                                    "Train_time_s": "{:.2f}", "Latency_ms_per_row": "{:.2f}",
                                    "Size_KB": "{:,.0f}"})
                 .background_gradient(subset=["RMSE"], cmap="RdYlGn_r")
                 .background_gradient(subset=["R2"], cmap="RdYlGn"),
                 width="stretch", hide_index=True)
    metric = st.radio("Compare by", ["RMSE", "MAE", "MAPE_%", "R2", "Train_time_s", "Size_KB"], horizontal=True)
    fig = px.bar(bench.sort_values(metric), x=metric, y="Model", color="Family", orientation="h", text_auto=".4s")
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Accuracy vs cost")
    fig = px.scatter(bench, x="Train_time_s", y="RMSE", size="Size_KB", color="Family", text="Model",
                     log_x=True, size_max=60)
    fig.update_traces(textposition="top center")
    fig.update_layout(height=480, xaxis_title="training time (s, log)", yaxis_title="test RMSE ($)")
    st.plotly_chart(fig, width="stretch")
    st.image(str(FIG_DIR / "viz_pred_vs_actual.png"), caption="Predicted vs actual on the test set")

# ------------------------------------------------------------------ Analysis reports
elif page == "Analysis Reports":
    st.title("Analysis reports")
    tabs = st.tabs(["EDA", "A · Feature ablation", "B · Visualisation", "C · Efficiency", "F · Interpretability"])
    groups = [
        ("eda_summary.md", ["eda_target_distribution", "eda_missing_values", "eda_key_relationships",
                            "eda_target_correlation", "eda_correlation_heatmap", "eda_feature_distributions",
                            "eda_sale_condition"]),
        ("ablation_summary.md", ["ablation_drop_group", "ablation_single_group", "ablation_topk", "ablation_pca"]),
        ("viz_summary.md", ["viz_class_separation", "viz_pred_vs_actual", "viz_residuals",
                            "viz_error_by_segment", "viz_residual_correlation"]),
        (None, ["efficiency_tradeoff", "efficiency_bars", "decision_tree_structure"]),
        ("interpret_summary.md", ["interp_permutation_importance", "interp_shap_compare", "interp_shap_beeswarm",
                                  "interp_shap_waterfall_expensive", "interp_shap_waterfall_cheap",
                                  "interp_partial_dependence"]),
    ]
    for tab, (md, figs) in zip(tabs, groups):
        with tab:
            if md and (REPORTS_DIR / md).exists():
                st.markdown((REPORTS_DIR / md).read_text())
            if md is None:
                bench = benchmark()
                st.markdown("Training time is single-threaded on the full training set. Latency is the median "
                            "time to predict one house through the full pipeline. Size is the compressed "
                            "joblib file.")
                st.dataframe(bench[["Model", "RMSE", "Train_time_s", "Tune_time_s", "Batch_infer_ms",
                                    "Latency_ms_per_row", "Throughput_rows_per_s", "Size_KB", "Complexity"]]
                             .round(2), width="stretch", hide_index=True)
            for f in figs:
                pth = FIG_DIR / f"{f}.png"
                if pth.exists():
                    st.image(str(pth), width="stretch")

# ------------------------------------------------------------------ Batch prediction
elif page == "Batch Prediction":
    st.title("Batch prediction")
    st.caption("Upload a CSV with Ames-format columns (original names with spaces, or tidy names, both work). "
               "Missing columns are filled with typical values. Download the template to see the format.")
    template = raw_data().drop(columns=["SalePrice"]).sample(5, random_state=1)
    st.download_button("⬇️ Download template CSV (5 example houses)", template.to_csv(index=False),
                       "ames_template.csv", "text/csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        df.columns = [_clean_name(c) for c in df.columns]
        if "Unnamed:0" in df.columns:
            df = df.drop(columns=["Unnamed:0"])
        missing = [c for c in D if c not in df.columns]
        for c in missing:
            df[c] = D[c]
        X = featurize(df)
        out = df.copy()
        for m in st.multiselect("Models to run", list(MODELS), default=[model_choice]):
            out[f"pred_{m}"] = np.expm1(MODELS[m].predict(X)).round(0)
        st.success(f"Predicted {len(out)} houses." + (f" Filled {len(missing)} missing columns with defaults."
                                                      if missing else ""))
        pred_cols = [c for c in out.columns if c.startswith("pred_")]
        front = [c for c in ["Neighborhood", "GrLivArea", "OverallQual", "YearBuilt", "SalePrice"] if c in out]
        st.dataframe(out[front + pred_cols], width="stretch")
        if "SalePrice" in out and pred_cols:
            mape = {c: float(np.mean(np.abs(out[c] - out["SalePrice"]) / out["SalePrice"]) * 100) for c in pred_cols}
            st.write("MAPE vs the provided SalePrice:", {k: f"{v:.2f}%" for k, v in mape.items()})
        st.download_button("⬇️ Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")

# ------------------------------------------------------------------ Data explorer
elif page == "Data Explorer":
    st.title("Explore the dataset")
    data = raw_data()
    c1, c2, c3 = st.columns(3)
    nbs = c1.multiselect("Neighbourhoods", sorted(data["Neighborhood"].unique()))
    qr = c2.slider("Overall quality", 1, 10, (1, 10))
    yr = c3.slider("Year built", int(data.YearBuilt.min()), 2010, (int(data.YearBuilt.min()), 2010))
    d = data[data.OverallQual.between(*qr) & data.YearBuilt.between(*yr)]
    if nbs:
        d = d[d.Neighborhood.isin(nbs)]
    st.caption(f"{len(d)} houses · median price {money(d.SalePrice.median()) if len(d) else '—'}")
    num_cols = [c for c in data.select_dtypes("number").columns if c not in ("Order", "PID")]
    x = st.selectbox("X axis", num_cols, index=num_cols.index("GrLivArea"))
    color = st.selectbox("Colour by", ["OverallQual", "Neighborhood", "BldgType", "SaleCondition", "YrSold"])
    fig = px.scatter(d, x=x, y="SalePrice", color=color, opacity=0.6, hover_data=["Neighborhood", "YearBuilt"])
    fig.update_layout(height=520, yaxis_tickprefix="$")
    st.plotly_chart(fig, width="stretch")
    fig = px.box(d, x="Neighborhood", y="SalePrice",
                 category_orders={"Neighborhood": d.groupby("Neighborhood").SalePrice.median().sort_values().index.tolist()})
    fig.update_layout(height=420, yaxis_tickprefix="$")
    st.plotly_chart(fig, width="stretch")
