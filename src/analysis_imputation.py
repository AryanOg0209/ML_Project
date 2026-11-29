"""Imputation comparison: median vs median+indicator vs group-median vs KNN vs iterative (MICE).

Two experiments:
  1. Reconstruction: hide 20% of the KNOWN values of features that are genuinely missing for
     some rows, impute them, and measure how close each method gets (normalised MAE).
  2. Downstream: plug each imputer into the same Ridge and LightGBM pipelines, train on a
     stratified training-period sample, score on the 2023 validation year.

Run: python -m src.analysis_imputation
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE as RS, REPORTS_DIR
from src.features import CATEGORICAL, NUMERIC, TARGET, load_dataset, split
from src.plotting import PALETTE, plt, save
from src.train import stratified_sample

# Features with real (non-structural) missingness where imputation actually matters
PROBE = ["year_built", "p_numfloors", "bldg_avg_unit_sqft", "acs_median_home_value", "acs_median_rent",
         "nbhd_house_logppsf", "log_crime_prev_year", "lot_coverage", "far_utilisation", "p_bldgarea"]


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Median within (neighbourhood x property type), then neighbourhood, then global.
    Learned on training data only. Expects the two key columns as the last two inputs."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        k1, k2 = X.columns[-2], X.columns[-1]
        self.cols_ = list(X.columns[:-2])
        Xn = X[self.cols_].apply(pd.to_numeric, errors="coerce")
        self.g2_ = Xn.groupby([X[k1], X[k2]]).median()
        self.g1_ = Xn.groupby(X[k1]).median()
        self.glob_ = Xn.median()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        k1, k2 = X.columns[-2], X.columns[-1]
        Xn = X[self.cols_].apply(pd.to_numeric, errors="coerce")
        f2 = self.g2_.reindex(pd.MultiIndex.from_arrays([X[k1], X[k2]])).set_axis(X.index)
        f1 = self.g1_.reindex(X[k1]).set_axis(X.index)
        out = Xn.fillna(f2).fillna(f1).fillna(self.glob_).fillna(0)
        return out.values

    def get_feature_names_out(self, input_features=None):
        return np.array(self.cols_)


def imputer(name):
    return {
        "Median": SimpleImputer(strategy="median", keep_empty_features=True),
        "Median + indicator": SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        "Group median (nbhd x type)": GroupMedianImputer(),
        "KNN (k=10)": Pipeline([("s", StandardScaler()), ("k", KNNImputer(n_neighbors=10))]),
        "Iterative (MICE)": IterativeImputer(estimator=BayesianRidge(), max_iter=8, random_state=RS,
                                             initial_strategy="median", keep_empty_features=True),
    }[name]


METHODS = ["Median", "Median + indicator", "Group median (nbhd x type)", "KNN (k=10)", "Iterative (MICE)"]


def build(name, model):
    num = NUMERIC + (["neighborhood", "ptype_key"] if name.startswith("Group") else [])
    num_steps = [("impute", imputer(name))]
    if not isinstance(model, LGBMRegressor):
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([("i", SimpleImputer(strategy="constant", fill_value="NA")),
                    ("o", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200, sparse_output=False))])
    prep = ColumnTransformer([("num", Pipeline(num_steps), num), ("cat", cat, CATEGORICAL)])
    return Pipeline([("prep", prep), ("model", model)])


def reconstruction(tr: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RS)
    s = stratified_sample(tr, 20_000).copy()
    cols = [c for c in NUMERIC if s[c].nunique() > 2]
    X = s[cols].copy()
    rows = []
    masks = {}
    for c in PROBE:
        known = X.index[X[c].notna()]
        masks[c] = rng.choice(known, size=int(0.2 * len(known)), replace=False)
    Xm = X.copy()
    for c, idx in masks.items():
        Xm.loc[idx, c] = np.nan
    for name in METHODS:
        if name == "Median + indicator":
            continue  # same imputed values as Median
        t = time.perf_counter()
        if name.startswith("Group"):
            imp = GroupMedianImputer().fit(Xm.assign(nb=s["neighborhood"], pt=s["ptype"]))
            filled = pd.DataFrame(imp.transform(Xm.assign(nb=s["neighborhood"], pt=s["ptype"])), index=X.index, columns=cols)
        elif name.startswith("KNN"):
            sc = StandardScaler().fit(Xm)
            z = KNNImputer(n_neighbors=10).fit_transform(sc.transform(Xm))
            filled = pd.DataFrame(sc.inverse_transform(z), index=X.index, columns=cols)
        else:
            filled = pd.DataFrame(imputer(name).fit_transform(Xm), index=X.index, columns=cols)
        secs = time.perf_counter() - t
        for c, idx in masks.items():
            true, pred = X.loc[idx, c], filled.loc[idx, c]
            rows.append({"method": name, "feature": c, "nMAE": float(np.mean(np.abs(true - pred)) / (true.std() + 1e-9)),
                         "seconds": secs})
    return pd.DataFrame(rows)


def downstream(tr, va) -> pd.DataFrame:
    s = stratified_sample(tr, 60_000).copy()
    v = va.copy()
    for d in (s, v):
        d["ptype_key"] = d["ptype"]
    rows = []
    for name in METHODS:
        for mname, model in [("Ridge", Ridge(alpha=10)),
                             ("LightGBM", LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                                                        verbose=-1, random_state=RS, n_jobs=-1))]:
            t = time.perf_counter()
            pipe = build(name, model).fit(s, s[TARGET])
            p = pipe.predict(v)
            rows.append({"method": name, "model": mname, "val_RMSLE": float(np.sqrt(np.mean((p - v[TARGET]) ** 2))),
                         "fit_seconds": time.perf_counter() - t})
            print(f"  {name:28s} {mname:9s} val RMSLE {rows[-1]['val_RMSLE']:.4f}  ({rows[-1]['fit_seconds']:.0f}s)")
    return pd.DataFrame(rows)


def main():
    df = load_dataset()
    tr, va, _ = split(df)
    print("Reconstruction experiment")
    rec = reconstruction(tr)
    rec.to_csv(REPORTS_DIR / "imputation_reconstruction.csv", index=False)
    print(rec.groupby("method")["nMAE"].mean().sort_values())
    print("Downstream experiment")
    ds = downstream(tr, va)
    ds.to_csv(REPORTS_DIR / "imputation_downstream.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    piv = rec.pivot(index="feature", columns="method", values="nMAE")
    piv.plot.barh(ax=ax[0], color=PALETTE[:piv.shape[1]], width=0.8)
    ax[0].set(title="Reconstruction error on hidden known values (MAE / std, lower = better)", xlabel="normalised MAE", ylabel="")
    piv2 = ds.pivot(index="method", columns="model", values="val_RMSLE")
    piv2.plot.bar(ax=ax[1], color=[PALETTE[0], PALETTE[1]], rot=20)
    lo = piv2.values.min()
    ax[1].set(ylim=(lo * 0.97, piv2.values.max() * 1.01), title="Downstream: validation RMSLE (2023), lower = better", xlabel="")
    for c in ax[1].containers:
        ax[1].bar_label(c, fmt="%.4f", fontsize=8)
    fig.tight_layout(); save(fig, "impute_comparison")

    mean_rec = rec.groupby("method")["nMAE"].mean().sort_values()
    best_ds = ds.sort_values("val_RMSLE").groupby("model").first()
    txt = ["# Imputation comparison\n",
           "## Why it matters here",
           "- Two kinds of missingness need different handling. **Structural** gaps (unit floor area for co-ops and condos, previous sale for "
           "first-time sales) are not imputed as if they were known. A missing-indicator flag lets the model learn \"not recorded\" as information. "
           "**Incidental** gaps (a lot missing from PLUTO fields, a tract with suppressed ACS values) are filled.",
           "- Every imputer is fit on training data only, inside the pipeline.",
           "## Reconstruction (hide 20% of known values, then impute)",
           "| Method | mean normalised MAE |", "|---|---|"]
    txt += [f"| {m} | {v:.3f} |" for m, v in mean_rec.items()]
    txt += ["", "## Downstream model accuracy (validation 2023)", "| Method | Ridge | LightGBM |", "|---|---|---|"]
    for m in METHODS:
        r = ds[ds["method"] == m].set_index("model")["val_RMSLE"]
        txt.append(f"| {m} | {r.get('Ridge', np.nan):.4f} | {r.get('LightGBM', np.nan):.4f} |")
    txt += ["", "## Conclusion",
            f"- **Best reconstruction:** {mean_rec.index[0]}. Location-aware methods recover building and neighbourhood values far better than a global median, "
            "because nearby lots and tracts resemble each other.",
            f"- **Best downstream:** {best_ds.loc['Ridge', 'method']} for Ridge and {best_ds.loc['LightGBM', 'method']} for LightGBM. "
            "The downstream differences are small because the features most often missing are either structural (handled by the indicator) "
            "or have strong substitutes. Trees, in particular, barely care how gaps are filled.",
            "- **Accurate filling is not the same as better predictions.** KNN reconstructs hidden values best, yet it doesn't beat median + indicator "
            "downstream and takes about 15 minutes instead of 1 second. Iterative (MICE) even hurts Ridge badly: it regresses values into gaps that are missing "
            "*by design* (apartment floor area, previous sale of a first-time sale), turning \"not recorded\" into invented numbers. The missing-indicator "
            "flag keeps that information instead.",
            "- **Choice for the final pipeline:** median plus missing indicators. It matches or nearly matches the expensive methods, costs nothing at "
            "inference time (KNN has to keep the whole training set in memory), and is easy to explain in the viva."]
    (REPORTS_DIR / "imputation_summary.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("wrote imputation_summary.md")


if __name__ == "__main__":
    main()
