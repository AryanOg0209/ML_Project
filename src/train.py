"""Model benchmarking + Analysis C (efficiency) + validation-weighted ensemble.

Protocol (chronological, same split and target for every model):
  train 2016-2022  ->  tune on validation 2023  ->  refit on train  ->  report on test 2024-25
  1. Random search: each candidate is fit on (a sample of) TRAIN and scored on VAL.
  2. The best config is refit on the full training period; train time is recorded.
  3. Test metrics in log space and in dollars, per period and per price segment.
  4. Ensemble: non-negative weights over model predictions, learned on VAL only.

Run: python -m src.train
"""
from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.model_selection import ParameterSampler

from src.artifacts import save_model
from src.config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.features import CATEGORICAL, FEATURE_GROUPS, FEATURES, NUMERIC, TARGET, load_dataset, split
from src.metrics import regression_report, segment_report
from src.models import MODEL_SPECS, SLOW, count_complexity, make
from src.plotting import PALETTE, plt, save, sns

N_ITER = {"default": 8, "Ridge": 12, "PCA + Ridge": 12, "Decision Tree": 12}
TUNE_ROWS = 120_000      # tuning sample for most models
SLOW_ROWS = 60_000       # tuning sample for RF / AdaBoost / sklearn GBM
EXTRA = ["neighborhood", "sale_date", "sale_price", "unit_key"]


def slug(name: str) -> str:
    s = "".join(ch if ch.isalnum() else "_" for ch in name.lower())
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def stratified_sample(df: pd.DataFrame, n: int, seed=RANDOM_STATE) -> pd.DataFrame:
    """Sample that preserves borough x property type x year x price decile proportions."""
    if len(df) <= n:
        return df
    dec = pd.qcut(df[TARGET], 10, labels=False, duplicates="drop")
    key = df["borough_name"] + df["ptype"] + df["sale_date"].dt.year.astype(str) + dec.astype(str)
    frac = n / len(df)
    return df.groupby(key, group_keys=False).sample(frac=frac, random_state=seed)


def time_inference(pipe, X, reps=3):
    b = []
    for _ in range(reps):
        t = time.perf_counter(); pipe.predict(X); b.append(time.perf_counter() - t)
    s = []
    for i in range(20):
        row = X.iloc[[i]]
        t = time.perf_counter(); pipe.predict(row); s.append(time.perf_counter() - t)
    return float(np.median(b)), float(np.median(s))


# The two single-threaded sklearn boosters take ~45 min to tune. When REUSE_PARAMS points to
# an earlier metadata file, their hyperparameters (found with this same protocol) are reused.
REUSE = {"AdaBoost", "Gradient Boosting"}


def tune(name, tr, va):
    space = MODEL_SPECS[name][2]
    if not space:
        return {}, np.nan
    reuse = os.environ.get("REUSE_PARAMS")
    if reuse and name in REUSE:
        params = json.loads(open(reuse, encoding="utf-8").read())["best_params"][name]
        print(f"  reusing tuned params from {reuse}: {params}")
        return params, np.nan
    sample = stratified_sample(tr, SLOW_ROWS if name in SLOW else TUNE_ROWS)
    n_iter = N_ITER.get(name, N_ITER["default"])
    best, best_rmse = None, np.inf
    for params in ParameterSampler(space, n_iter=n_iter, random_state=RANDOM_STATE):
        pipe = make(name, params).fit(sample[FEATURES + EXTRA], sample[TARGET])
        r = float(np.sqrt(np.mean((pipe.predict(va[FEATURES + EXTRA]) - va[TARGET]) ** 2)))
        if r < best_rmse:
            best, best_rmse = params, r
    print(f"  tuned on {len(sample):,} rows, {n_iter} configs -> val RMSLE {best_rmse:.4f}")
    return best, best_rmse


def main():
    df = load_dataset()
    tr, va, te = split(df)
    print(f"train {len(tr):,} | val {len(va):,} | test {len(te):,} | features {len(FEATURES)}")
    cols = FEATURES + EXTRA
    rows, test_pred, val_pred, best_params = [], {}, {}, {}

    for name in MODEL_SPECS:
        print(f"\n=== {name} ===")
        t0 = time.perf_counter()
        params, _ = tune(name, tr, va)
        tune_time = time.perf_counter() - t0
        best_params[name] = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}

        pipe = make(name, params)
        t = time.perf_counter(); pipe.fit(tr[cols], tr[TARGET]); fit_time = time.perf_counter() - t
        p_va, p_te = pipe.predict(va[cols]), pipe.predict(te[cols])
        p_tr = pipe.predict(tr[cols].iloc[:50_000])
        batch_t, single_t = time_inference(pipe, te[cols].iloc[:20_000])
        path = MODELS_DIR / f"{slug(name)}.joblib"
        save_model(pipe, path)
        kind, n = count_complexity(pipe)
        extra = f" ({pipe.named_steps['pca'].n_components_} PCs)" if "pca" in pipe.named_steps else ""

        rep = regression_report(te[TARGET].values, p_te)
        rows.append({"Model": name, "Family": MODEL_SPECS[name][0],
                     "Train_RMSLE": regression_report(tr[TARGET].values[:50_000], p_tr)["RMSLE"],
                     "Val_RMSLE": regression_report(va[TARGET].values, p_va)["RMSLE"], **rep,
                     "Train_time_s": fit_time, "Tune_time_s": tune_time,
                     "Batch_infer_ms_per_1k": batch_t * 1000 / 20,
                     "Latency_ms_per_row": single_t * 1000,
                     "Size_KB": path.stat().st_size / 1024,
                     "Complexity": f"{n:,} {kind}{extra}", "Complexity_n": n, "file": path.name})
        val_pred[name], test_pred[name] = p_va, p_te
        print(f"  val RMSLE {rows[-1]['Val_RMSLE']:.4f} | test RMSLE {rep['RMSLE']:.4f} "
              f"MdAPE {rep['MdAPE_%']:.1f}% R2(log) {rep['R2_log']:.3f} | fit {fit_time:.1f}s")

    # ---------------- ensemble: NNLS weights on validation predictions (never sees test)
    cand = [n for n in val_pred if MODEL_SPECS[n][0] != "Baseline"]
    A = np.column_stack([val_pred[n] for n in cand])
    w, _ = nnls(A, va[TARGET].values)
    w = w / w.sum()
    weights = {n: float(wi) for n, wi in zip(cand, w) if wi > 1e-3}
    print("\nEnsemble weights (learned on 2023 validation):", {k: round(v, 3) for k, v in weights.items()})
    ens_val = sum(val_pred[n] * wi for n, wi in weights.items())
    ens_te = sum(test_pred[n] * wi for n, wi in weights.items())
    rep = regression_report(te[TARGET].values, ens_te)
    sel = [r for r in rows if r["Model"] in weights]
    rows.append({"Model": "Ensemble (val-weighted)", "Family": "Ensemble", "Train_RMSLE": np.nan,
                 "Val_RMSLE": regression_report(va[TARGET].values, ens_val)["RMSLE"], **rep,
                 "Train_time_s": sum(r["Train_time_s"] for r in sel), "Tune_time_s": 0,
                 "Batch_infer_ms_per_1k": sum(r["Batch_infer_ms_per_1k"] for r in sel),
                 "Latency_ms_per_row": sum(r["Latency_ms_per_row"] for r in sel),
                 "Size_KB": sum(r["Size_KB"] for r in sel),
                 "Complexity": f"{len(weights)} models", "Complexity_n": 0, "file": ""})
    test_pred["Ensemble (val-weighted)"] = ens_te
    val_pred["Ensemble (val-weighted)"] = ens_val

    bench = pd.DataFrame(rows).sort_values("RMSLE").reset_index(drop=True)
    bench.to_csv(REPORTS_DIR / "benchmark.csv", index=False)

    out = te[["sale_date", "sale_price", "borough_name", "ptype", "class_name", "neighborhood",
              "is_repeat_sale", "latitude", "longitude", "gross_square_feet", "building_age"]].copy()
    for n, p in test_pred.items():
        out[n] = np.exp(p)
    out.to_parquet(REPORTS_DIR / "test_predictions.parquet")
    segs = segment_report(te, test_pred)
    segs.to_csv(REPORTS_DIR / "benchmark_segments.csv", index=False)

    best = bench[bench["Family"] != "Ensemble"].iloc[0]["Model"]
    resid = te[TARGET].values - test_pred[best]
    meta = {
        "best_model": best, "ensemble_weights": weights,
        "models": {r["Model"]: r["file"] for r in rows if r["file"]},
        "features": FEATURES, "numeric": NUMERIC, "categorical": CATEGORICAL,
        "feature_groups": FEATURE_GROUPS, "best_params": best_params,
        "residual_quantiles_log": {q: float(np.quantile(resid, q)) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)},
        "rows": {"train": len(tr), "val": len(va), "test": len(te)},
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    show = ["Model", "Val_RMSLE", "RMSLE", "MdAPE_%", "MAE", "RMSE", "R2_log", "R2", "Train_time_s", "Size_KB"]
    print("\n", bench[show].round(4).to_string(index=False))
    plot_benchmark(bench)
    plot_efficiency(bench)
    plot_segments(segs)
    plot_decision_tree()


def plot_decision_tree():
    import joblib as jl
    from sklearn.tree import plot_tree
    from src.inference import friendly
    pipe = jl.load(MODELS_DIR / f"{slug('Decision Tree')}.joblib")
    names = [friendly(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(pipe.named_steps["model"], max_depth=3, feature_names=names, filled=True, rounded=True,
              fontsize=8, ax=ax, impurity=False, precision=2)
    ax.set_title("Decision Tree: top 4 levels (value = mean log price in the node)")
    save(fig, "benchmark_decision_tree_structure")


# ------------------------------------------------------------------ figures
FAM_COL = {"Baseline": "#9aa3ad", "Linear": PALETTE[0], "PCA": PALETTE[4], "Tree": PALETTE[5],
           "Bagging": PALETTE[2], "Boosting": PALETTE[1], "Ensemble": PALETTE[3]}


def plot_benchmark(b):
    bs = b.sort_values("RMSLE", ascending=False)
    col = [FAM_COL[f] for f in bs["Family"]]
    fig, ax = plt.subplots(1, 3, figsize=(17, 6))
    for a, m, title, fmt in [(ax[0], "RMSLE", "Test RMSLE (log price, lower = better)", "{:.3f}"),
                             (ax[1], "MdAPE_%", "Median abs. % error (lower = better)", "{:.1f}%"),
                             (ax[2], "MAE", "MAE in USD (lower = better)", "${:,.0f}")]:
        a.barh(bs["Model"], bs[m], color=col)
        for i, v in enumerate(bs[m]):
            a.text(v, i, " " + fmt.format(v), va="center", fontsize=8)
        a.set(title=title)
        if a is not ax[0]:
            a.set_yticklabels([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAM_COL.values()]
    fig.legend(handles, FAM_COL.keys(), loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Benchmark on the 2024-25 test period (trained on 2016-22, tuned on 2023)", fontweight="bold")
    fig.tight_layout()
    save(fig, "benchmark_metrics")


def plot_efficiency(b):
    b = b[b["Family"] != "Baseline"].copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(b["Train_time_s"], b["RMSLE"], s=60 + b["Size_KB"] / b["Size_KB"].max() * 1500,
               c=[FAM_COL[f] for f in b["Family"]], alpha=0.7, edgecolor="k")
    for _, r in b.iterrows():
        ax.annotate(r["Model"], (r["Train_time_s"], r["RMSLE"]), xytext=(7, 4),
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set(xlabel="Training time on the full training period (s, log)", ylabel="Test RMSLE",
           title="Accuracy vs computational cost (bubble = model size on disk)")
    save(fig, "efficiency_tradeoff")

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for a, c, t in [(ax[0], "Train_time_s", "Training time (s)"),
                    (ax[1], "Latency_ms_per_row", "Single-row latency (ms)"),
                    (ax[2], "Size_KB", "Model size on disk (KB)")]:
        s = b.sort_values(c)
        sns.barplot(x=s[c], y=s["Model"], ax=a, color=PALETTE[0])
        a.set_xscale("log"); a.set(title=t + " (log scale)", xlabel="", ylabel="")
        for i, v in enumerate(s[c]):
            a.text(v, i, f" {v:,.2f}" if v < 100 else f" {v:,.0f}", va="center", fontsize=8)
    fig.tight_layout()
    save(fig, "efficiency_bars")
    b = b.sort_values("Train_time_s")
    pareto, best = [], np.inf
    for _, r in b.iterrows():
        if r["RMSLE"] < best:
            pareto.append(r["Model"]); best = r["RMSLE"]
    (REPORTS_DIR / "efficiency_pareto.json").write_text(json.dumps(pareto, indent=2), encoding="utf-8")
    print("Pareto front (accuracy vs train time):", pareto)


def plot_segments(segs):
    piv = segs[segs["segment_type"] == "price band"].pivot(index="model", columns="segment", values="MdAPE_%")
    order = ["Bottom 10%", "10-50%", "50-90%", "Top 10%"]
    piv = piv[[c for c in order if c in piv]]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(piv.sort_values(piv.columns[-1]), annot=True, fmt=".1f", cmap="RdYlGn_r", ax=ax)
    ax.set(title="Median abs. % error by true price band (test)", xlabel="", ylabel="")
    save(fig, "benchmark_price_bands")


if __name__ == "__main__":
    main()
