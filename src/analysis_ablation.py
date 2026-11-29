"""Analysis A: feature analysis & ablation studies, run across ALL models.

Experiments (each model refit with its tuned hyperparameters, scored on the held-out test set):
  A1. Leave-one-group-out : drop each feature group (Size, Quality, Age, ...).
  A2. Single-group-only   : train on just one group.
  A3. Feature engineering : with vs without our engineered features.
  A4. Top-k selection     : keep the k features with the highest mutual information (computed on TRAIN).
  A5. PCA sweep           : PCA with n components before the model, plus a scree plot.

The test set is used only to describe the effect of each change. No model or
hyperparameter is chosen from these numbers, so there's no selection leakage.

Run: python -m src.analysis_ablation
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.pipeline import Pipeline

from src.artifacts import load_meta
from src.config import RANDOM_STATE, REPORTS_DIR
from src.data import FEATURE_GROUPS, build_preprocessor, get_data, split_columns
from src.metrics import regression_report
from src.models import MODEL_SPECS, make_pipeline
from src.plotting import plt, save, sns

ENGINEERED = ["TotalSF", "HouseAge", "RemodAge", "IsRemodeled", "TotalBath", "TotalPorchSF",
              "QualxArea", "HasGarage", "HasBsmt", "HasFireplace", "HasPool", "Has2ndFlr"]


def fit_eval(model, cols, X_tr, X_te, y_tr, y_te, params, pca=None):
    num, cat = split_columns(X_tr[cols])
    pipe = make_pipeline(model, num, cat, params)
    if pca is not None:  # insert/override PCA step
        steps = [("prep", build_preprocessor(num, cat)),
                 ("pca", PCA(n_components=pca, random_state=RANDOM_STATE)),
                 ("model", pipe.named_steps["model"])]
        pipe = Pipeline(steps)
    elif "pca" in pipe.named_steps:
        # A count tuned on all features can exceed the encoded width of a subset.
        components = pipe.named_steps["pca"].n_components
        if isinstance(components, (int, np.integer)):
            encoded = pipe.named_steps["prep"].fit_transform(X_tr[cols])
            pipe.set_params(pca__n_components=min(components, *encoded.shape))
    pipe.fit(X_tr[cols], y_tr)
    return regression_report(y_te, pipe.predict(X_te[cols]))


def run(jobs, X_tr, X_te, y_tr, y_te, params):
    res = Parallel(n_jobs=-1)(
        delayed(fit_eval)(m, cols, X_tr, X_te, y_tr, y_te,
                          {k: v for k, v in params[m].items() if not k.startswith("pca__")} if pca else params[m],
                          pca)
        for (_, m, cols, pca) in jobs)
    return pd.DataFrame([{"Config": cfg, "Model": m, **r} for (cfg, m, _, _), r in zip(jobs, res)])


def main():
    X_tr, X_te, y_tr, y_te, _ = get_data()
    meta = load_meta()
    params = meta["best_params"]
    models = list(MODEL_SPECS)
    allc = list(X_tr.columns)

    # ---------------- A1/A2/A3: group ablations
    jobs = [("All features", m, allc, None) for m in models]
    for g, cols in FEATURE_GROUPS.items():
        jobs += [(f"− {g}", m, [c for c in allc if c not in cols], None) for m in models]
        jobs += [(f"only {g}", m, cols, None) for m in models]
    jobs += [("− Engineered", m, [c for c in allc if c not in ENGINEERED], None) for m in models]
    print(f"A1–A3: {len(jobs)} fits ...")
    grp = run(jobs, X_tr, X_te, y_tr, y_te, params)
    grp.to_csv(REPORTS_DIR / "ablation_groups.csv", index=False)

    base = grp[grp.Config == "All features"].set_index("Model")["RMSLE"]
    drop = grp[grp.Config.str.startswith("−")].copy()
    drop["ΔRMSLE_%"] = (drop["RMSLE"] / drop["Model"].map(base) - 1) * 100
    piv = drop.pivot(index="Config", columns="Model", values="ΔRMSLE_%")[models]
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(piv, annot=True, fmt="+.1f", cmap="Reds", ax=ax, cbar_kws={"label": "% RMSLE increase"})
    ax.set(title="A1 · Leave-one-group-out: % change in test RMSLE when a feature group is removed",
           xlabel="", ylabel="")
    ax.tick_params(axis="x", rotation=25)
    save(fig, "ablation_drop_group")

    only = grp[grp.Config.str.startswith("only")].pivot(index="Config", columns="Model", values="R2")[models]
    only = only.loc[only.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    sns.heatmap(only, annot=True, fmt=".2f", cmap="Blues", ax=ax, vmin=0, vmax=1,
                cbar_kws={"label": "test R²"})
    ax.set(title="A2 · Single-group-only: test R² using ONE feature group", xlabel="", ylabel="")
    ax.tick_params(axis="x", rotation=25)
    save(fig, "ablation_single_group")

    # ---------------- A4: top-k by mutual information (train only)
    num, cat = split_columns(X_tr)
    Xmi = X_tr.copy()
    for c in cat:
        Xmi[c] = Xmi[c].astype("category").cat.codes
    Xmi = Xmi.fillna(Xmi.median())
    mi = pd.Series(mutual_info_regression(Xmi, y_tr, discrete_features=[c in cat for c in Xmi.columns],
                                          random_state=RANDOM_STATE), index=Xmi.columns)
    mi = mi.sort_values(ascending=False)
    mi.to_csv(REPORTS_DIR / "mutual_information.csv", header=["MI"])
    ks = [3, 5, 10, 20, 35, 50, len(allc)]
    jobs = [(k, m, list(mi.index[:k]), None) for k in ks[:-1] for m in models]
    print(f"A4: {len(jobs)} fits ...")
    topk = run(jobs, X_tr, X_te, y_tr, y_te, params)
    # Keep the same full-feature control for every comparison. Reordering columns
    # by MI can change the splits chosen by a seeded tree.
    control = grp.loc[grp.Config == "All features"].assign(Config=len(allc))
    topk = pd.concat([topk, control], ignore_index=True)
    topk.to_csv(REPORTS_DIR / "ablation_topk.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    for m in models:
        d = topk[topk.Model == m]
        ax[0].plot(d.Config, d.RMSE, marker="o", label=m)
    ax[0].set_xscale("log"); ax[0].set_xticks(ks); ax[0].set_xticklabels(ks)
    ax[0].set(xlabel="k = number of top-MI features kept", ylabel="Test RMSE (USD)",
              title="A4 · Feature selection: accuracy vs number of features")
    ax[0].legend(fontsize=7, ncol=2)
    sns.barplot(x=mi.head(20).values, y=mi.head(20).index, ax=ax[1], color="#3aa57a")
    ax[1].set(title="Top 20 features by mutual information with log price (train)", xlabel="MI (nats)")
    fig.tight_layout()
    save(fig, "ablation_topk")

    # ---------------- A5: PCA sweep
    prep = build_preprocessor(num, cat).fit(X_tr)
    Z = prep.transform(X_tr)
    ev = PCA(random_state=RANDOM_STATE).fit(Z).explained_variance_ratio_
    cum = np.cumsum(ev)
    comps = [2, 5, 10, 20, 30, 50, 75, 100, 150]
    pca_models = ["Ridge (baseline)", "Decision Tree", "Random Forest", "Gradient Boosting",
                  "XGBoost", "LightGBM", "CatBoost"]
    jobs = [(n, m, allc, n) for n in comps for m in pca_models]
    print(f"A5: {len(jobs)} fits ...")
    pcs = run(jobs, X_tr, X_te, y_tr, y_te, params)
    pcs.to_csv(REPORTS_DIR / "ablation_pca.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    ax[0].bar(range(1, 41), ev[:40], color="#2a6fdb", label="individual")
    ax2 = ax[0].twinx()
    ax2.plot(range(1, len(cum) + 1), cum, color="#c4455a", label="cumulative")
    for t in (0.8, 0.9, 0.95):
        n = int(np.searchsorted(cum, t) + 1)
        ax2.axhline(t, ls=":", c="grey"); ax2.text(len(cum) * 0.6, t - 0.04, f"{t:.0%} → {n} PCs", fontsize=8)
    ax2.set_ylim(0, 1.02); ax2.grid(False)
    ax[0].set(title="A5 · PCA scree plot (standardised + one-hot features)",
              xlabel="principal component", ylabel="explained variance ratio")
    full = topk[topk.Config == len(allc)].set_index("Model")["RMSE"]
    for i, m in enumerate(pca_models):
        d = pcs[pcs.Model == m]
        line, = ax[1].plot(d.Config, d.RMSE, marker="o", label=m)
        ax[1].axhline(full[m], color=line.get_color(), ls=":", lw=0.8)
    ax[1].set_xscale("log"); ax[1].set_xticks(comps); ax[1].set_xticklabels(comps)
    ax[1].set(xlabel="number of principal components", ylabel="Test RMSE (USD)",
              title="Accuracy with PCA features (dotted = same model on all original features)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "ablation_pca")

    # ---------------- text summary
    lines = ["# Analysis A — Feature ablation summary\n",
             "**A1 Leave-one-group-out** (mean % RMSLE increase across models):"]
    for cfg, v in piv.mean(axis=1).items():
        lines.append(f"- {cfg}: {v:+.1f}%")
    lines.append("\n**A2 Single group only** (mean test R² across models):")
    for cfg, v in only.mean(axis=1).items():
        lines.append(f"- {cfg}: {v:.3f}")
    best_k = topk.groupby("Config")["RMSE"].mean()
    lines.append("\n**A4 Top-k MI features** (mean test RMSE across models): " +
                 ", ".join(f"k={k}: ${v:,.0f}" for k, v in best_k.items()))
    lines.append(f"\n**A5 PCA:** {int(np.searchsorted(cum, .95) + 1)} of {Z.shape[1]} components keep 95% of variance.")
    for m in pca_models:
        d = pcs[pcs.Model == m].set_index("Config")["RMSE"]
        lines.append(f"- {m}: best with PCA ${d.min():,.0f} at {d.idxmin()} PCs vs ${full[m]:,.0f} on original features")
    (REPORTS_DIR / "ablation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
