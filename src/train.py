"""Model benchmarking + Analysis C (efficiency).

For each model:
  1. RandomizedSearchCV (5-fold CV on TRAIN only) to pick hyperparameters.
  2. Refit on the full training set; record training time.
  3. Evaluate on the untouched TEST set: RMSE, MAE, MAPE, R², RMSLE.
  4. Measure batch inference time, single-row latency, size on disk, structural complexity.
  5. Save the fitted pipeline to models/<slug>.joblib.

Run: python -m src.train
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.tree import plot_tree
from src.artifacts import save_model

from src.config import CV_FOLDS, MODELS_DIR, N_ITER_SEARCH, RANDOM_STATE, REPORTS_DIR
from src.data import FEATURE_GROUPS, get_data, split_columns, ui_defaults
from src.metrics import regression_report
from src.models import MODEL_SPECS, count_complexity, make_pipeline, search_space
from src.plotting import PALETTE, plt, save, sns


def slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_").replace("__", "_")


def time_inference(pipe, X, reps=5):
    batch = []
    for _ in range(reps):
        t = time.perf_counter(); pipe.predict(X); batch.append(time.perf_counter() - t)
    single = []
    for i in range(30):
        row = X.iloc[[i]]
        t = time.perf_counter(); pipe.predict(row); single.append(time.perf_counter() - t)
    return float(np.median(batch)), float(np.median(single))


def main():
    X_tr, X_te, y_tr, y_te, raw = get_data()
    num_cols, cat_cols = split_columns(X_tr)
    cv = KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, preds, best_params = [], {"y_true": np.expm1(y_te).values}, {}

    for name in MODEL_SPECS:
        print(f"\n=== {name} ===")
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            make_pipeline(name, num_cols, cat_cols), search_space(name),
            n_iter=N_ITER_SEARCH, cv=cv, scoring="neg_root_mean_squared_error",
            n_jobs=-1, random_state=RANDOM_STATE, refit=False)
        search.fit(X_tr, y_tr)
        tune_time = time.perf_counter() - t0
        bi = search.best_index_
        params = search.best_params_
        best_params[name] = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        cv_rmsle, cv_std = -search.cv_results_["mean_test_score"][bi], search.cv_results_["std_test_score"][bi]

        pipe = make_pipeline(name, num_cols, cat_cols, params)
        t = time.perf_counter(); pipe.fit(X_tr, y_tr); fit_time = time.perf_counter() - t
        y_pred = pipe.predict(X_te)
        batch_t, single_t = time_inference(pipe, X_te)

        path = MODELS_DIR / f"{slug(name)}.joblib"
        save_model(pipe, path)
        kind, n = count_complexity(pipe)
        extra = ""
        if "pca" in pipe.named_steps:
            extra = f" ({pipe.named_steps['pca'].n_components_} PCs)"

        rep = regression_report(y_te, y_pred)
        rows.append({"Model": name, "Family": MODEL_SPECS[name][0],
                     "CV_RMSLE": cv_rmsle, "CV_RMSLE_std": cv_std, **rep,
                     "Train_time_s": fit_time, "Tune_time_s": tune_time,
                     "Batch_infer_ms": batch_t * 1000, "Latency_ms_per_row": single_t * 1000,
                     "Throughput_rows_per_s": len(X_te) / batch_t,
                     "Size_KB": path.stat().st_size / 1024,
                     "Complexity": f"{n:,} {kind}{extra}", "Complexity_n": n,
                     "file": path.name})
        preds[name] = np.expm1(y_pred)
        print(f"  CV RMSLE {cv_rmsle:.4f}±{cv_std:.4f} | test RMSE ${rep['RMSE']:,.0f} "
              f"R² {rep['R2']:.4f} | fit {fit_time:.2f}s | {path.stat().st_size/1024:.0f} KB")

    bench = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    bench.to_csv(REPORTS_DIR / "benchmark.csv", index=False)
    pd.DataFrame(preds, index=X_te.index).to_csv(REPORTS_DIR / "test_predictions.csv")
    best = bench.loc[bench["CV_RMSLE"].idxmin(), "Model"]

    meta = {
        "best_model": best,
        "models": {r["Model"]: r["file"] for r in rows},
        "num_cols": num_cols, "cat_cols": cat_cols,
        "feature_groups": FEATURE_GROUPS,
        "best_params": best_params,
        "ui_defaults": ui_defaults(raw.loc[X_tr.index]),
        "category_levels": {c: sorted(map(str, raw[c].dropna().unique()))
                            for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])},
        "train_rows": len(X_tr), "test_rows": len(X_te),
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print("\n", bench[["Model", "CV_RMSLE", "RMSE", "MAE", "MAPE_%", "R2", "Train_time_s",
                       "Latency_ms_per_row", "Size_KB"]].round(4).to_string(index=False))
    print(f"\nBest model: {best}")

    plot_benchmark(bench)
    plot_efficiency(bench)
    plot_decision_tree(num_cols, cat_cols)


# ------------------------------------------------------------------ figures
def plot_benchmark(b):
    colors = {f: PALETTE[i] for i, f in enumerate(b["Family"].unique())}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    bs = b.sort_values("RMSE", ascending=False)
    ax[0].barh(bs["Model"], bs["RMSE"], color=[colors[f] for f in bs["Family"]])
    for i, v in enumerate(bs["RMSE"]):
        ax[0].text(v, i, f" ${v:,.0f}", va="center", fontsize=8)
    ax[0].set(title="Test RMSE (USD, lower is better)", xlabel="RMSE")
    ax[1].barh(bs["Model"], bs["R2"], color=[colors[f] for f in bs["Family"]])
    ax[1].set(xlim=(max(0.6, bs["R2"].min() - 0.03), 1), title="Test R² (higher is better)")
    for i, v in enumerate(bs["R2"]):
        ax[1].text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax[1].set_yticklabels([])
    ax[2].barh(bs["Model"], bs["CV_RMSLE"], xerr=bs["CV_RMSLE_std"],
               color=[colors[f] for f in bs["Family"]], capsize=3)
    ax[2].set(title="5-fold CV RMSLE ± std (train set)", xlabel="RMSLE")
    ax[2].set_yticklabels([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, colors.keys(), loc="lower center", ncol=len(colors), frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Model benchmark — Ames Housing (585 held-out houses)", fontweight="bold")
    fig.tight_layout()
    save(fig, "benchmark_metrics")


def plot_efficiency(b):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sc = ax.scatter(b["Train_time_s"], b["RMSE"], s=40 + b["Size_KB"] / b["Size_KB"].max() * 900,
                    c=[PALETTE[i % 10] for i in range(len(b))], alpha=0.75, edgecolor="k")
    for _, r in b.iterrows():
        ax.annotate(r["Model"], (r["Train_time_s"], r["RMSE"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set(xlabel="Training time (s, log scale, single thread)", ylabel="Test RMSE (USD)",
           title="Accuracy vs computational cost (bubble size = model size on disk)")
    save(fig, "efficiency_tradeoff")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for a, col, title in [(ax[0], "Train_time_s", "Training time (s)"),
                          (ax[1], "Latency_ms_per_row", "Single-row latency (ms)"),
                          (ax[2], "Size_KB", "Model size on disk (KB, compressed)")]:
        s = b.sort_values(col)
        sns.barplot(x=s[col], y=s["Model"], ax=a, color="#2a6fdb")
        a.set_xscale("log"); a.set(title=title + " — log scale", xlabel="", ylabel="")
        for i, v in enumerate(s[col]):
            a.text(v, i, f" {v:,.2f}" if v < 100 else f" {v:,.0f}", va="center", fontsize=8)
    fig.tight_layout()
    save(fig, "efficiency_bars")

    # Pareto front: models not beaten on BOTH accuracy and train time
    b = b.sort_values("Train_time_s")
    pareto, best = [], np.inf
    for _, r in b.iterrows():
        if r["RMSE"] < best:
            pareto.append(r["Model"]); best = r["RMSE"]
    (REPORTS_DIR / "efficiency_pareto.json").write_text(json.dumps(pareto, indent=2))
    print("Pareto-efficient models (accuracy vs train time):", pareto)


def plot_decision_tree(num_cols, cat_cols):
    pipe = joblib.load(MODELS_DIR / f"{slug('Decision Tree')}.joblib")
    names = pipe.named_steps["prep"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(pipe.named_steps["model"], max_depth=3, feature_names=names, filled=True,
              rounded=True, fontsize=8, ax=ax, impurity=False, precision=2)
    ax.set_title("Decision Tree — top 4 levels (values are log price)")
    save(fig, "decision_tree_structure")


if __name__ == "__main__":
    main()
