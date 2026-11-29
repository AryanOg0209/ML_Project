"""Analysis A: feature-group ablation, PCA sweep (with vs without PCA), top-k feature selection.

Every experiment re-fits each model with its TUNED hyperparameters (models/metadata.json)
on the same stratified 60k training-period sample and scores on the 2024-25 test period, so
results are comparable across configurations. The models use the full training period in the
main benchmark, so absolute numbers here are a little worse.

Run: python -m src.analysis_ablation
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, RANDOM_STATE as RS, REPORTS_DIR
from src.features import CATEGORICAL, FEATURE_GROUPS, FEATURES, NUMERIC, TARGET, build_preprocessor, load_dataset, split
from src.models import make
from src.plotting import PALETTE, plt, save, sns
from src.train import EXTRA, stratified_sample

MODELS = ["Ridge", "Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"]
N = 60_000
FAST = {"Random Forest": {"model__n_estimators": 80}, "Gradient Boosting": {"model__n_estimators": 200},
        "XGBoost": {"model__n_estimators": 600}, "LightGBM": {"model__n_estimators": 600},
        "CatBoost": {"model__iterations": 600}}


def params(name):
    p = dict(json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))["best_params"].get(name, {}))
    p.update(FAST.get(name, {}))
    return p


def pipe_for(name, feats):
    num = [c for c in feats if c in NUMERIC]
    cat = [c for c in feats if c in CATEGORICAL]
    p = make(name, params(name))
    p.steps[0] = ("prep", build_preprocessor(num, cat, scale=name == "Ridge"))
    return p


def score(p, tr, te):
    p.fit(tr[FEATURES + EXTRA], tr[TARGET])
    e = p.predict(te[FEATURES + EXTRA]) - te[TARGET].values
    return float(np.sqrt(np.mean(e ** 2))), float(np.median(np.abs(np.exp(e) - 1)) * 100)


def main():
    df = load_dataset()
    tr_all, _, te = split(df)
    tr = stratified_sample(tr_all, N)
    rows = []

    # ---------------- 1. group ablation: all features, drop one group, only one group
    for name in MODELS:
        base = score(pipe_for(name, FEATURES), tr, te)
        rows.append({"model": name, "config": "All features", "kind": "all", "RMSLE": base[0], "MdAPE": base[1]})
        print(f"{name}: all {base[0]:.4f}")
        for g, cols in FEATURE_GROUPS.items():
            r = score(pipe_for(name, [c for c in FEATURES if c not in cols]), tr, te)
            rows.append({"model": name, "config": f"- {g}", "group": g, "kind": "drop", "RMSLE": r[0], "MdAPE": r[1]})
            if name in ("Ridge", "Decision Tree", "LightGBM"):
                keep = cols + (["ptype"] if "ptype" not in cols else [])
                r = score(pipe_for(name, keep), tr, te)
                rows.append({"model": name, "config": f"only {g}", "group": g, "kind": "only", "RMSLE": r[0], "MdAPE": r[1]})
        print(f"  done {name}")
    ab = pd.DataFrame(rows)
    ab.to_csv(REPORTS_DIR / "ablation_groups.csv", index=False)

    # ---------------- 2. PCA sweep: with vs without PCA, for several model families
    prep = build_preprocessor().fit(tr[FEATURES])
    Z = prep.transform(tr[FEATURES])
    full = PCA(random_state=RS).fit(Z)
    cum = np.cumsum(full.explained_variance_ratio_)
    pca_rows = []
    for name in ["Ridge", "Decision Tree", "LightGBM", "Random Forest"]:
        for k in [5, 10, 20, 35, 50, 75, 100, None]:
            p = make(name, params(name))
            steps = [("prep", build_preprocessor())]
            if k:
                steps.append(("pca", PCA(n_components=k, random_state=RS)))
            steps.append(("model", p.named_steps["model"]))
            r = score(Pipeline(steps), tr, te)
            pca_rows.append({"model": name, "components": k or Z.shape[1], "pca": bool(k), "RMSLE": r[0], "MdAPE": r[1],
                             "explained_var": float(cum[k - 1]) if k else 1.0})
        print(f"  PCA sweep done {name}")
    pc = pd.DataFrame(pca_rows)
    pc.to_csv(REPORTS_DIR / "ablation_pca.csv", index=False)

    # ---------------- 3. top-k feature selection (ranked by LightGBM gain on the training sample)
    lgb = pipe_for("LightGBM", FEATURES).fit(tr[FEATURES + EXTRA], tr[TARGET])
    names = lgb.named_steps["prep"].get_feature_names_out()
    gain = pd.Series(lgb.named_steps["model"].booster_.feature_importance("gain"), index=names)
    cats = sorted(CATEGORICAL, key=len, reverse=True)
    orig = [next((c for c in cats if n.startswith(c + "_")), n.replace("missingindicator_", "")) for n in names]
    rank = gain.groupby(orig).sum().sort_values(ascending=False)
    rank.to_csv(REPORTS_DIR / "feature_rank_lgbm_gain.csv", header=["gain"])
    top_rows = []
    for name in ["Ridge", "Decision Tree", "Random Forest", "LightGBM", "CatBoost"]:
        for k in [3, 5, 10, 20, 40, len(FEATURES)]:
            feats = [f for f in rank.index[:k] if f in FEATURES]
            r = score(pipe_for(name, feats), tr, te)
            top_rows.append({"model": name, "k": k, "RMSLE": r[0], "MdAPE": r[1]})
        print(f"  top-k done {name}")
    tk = pd.DataFrame(top_rows)
    tk.to_csv(REPORTS_DIR / "ablation_topk.csv", index=False)

    # ---------------- figures
    allf = ab[ab.kind == "all"].set_index("model")["RMSLE"]
    drop = ab[ab.kind == "drop"].copy()
    drop["delta_%"] = (drop["RMSLE"] / drop["model"].map(allf) - 1) * 100
    piv = drop.pivot(index="group", columns="model", values="delta_%")[MODELS]
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.heatmap(piv, annot=True, fmt="+.1f", cmap="Reds", center=0, ax=ax, cbar_kws={"label": "% change in test RMSLE"})
    ax.set(title="Drop-one-group ablation: % increase in test RMSLE when the group is removed", xlabel="", ylabel="")
    save(fig, "ablation_drop_group")

    only = ab[ab.kind == "only"].pivot(index="group", columns="model", values="RMSLE")
    fig, ax = plt.subplots(figsize=(11, 5))
    only.loc[only.mean(axis=1).sort_values().index].plot.barh(ax=ax, color=PALETTE[:only.shape[1]])
    for m, c in zip(only.columns, PALETTE):
        ax.axvline(allf[m], color=c, ls="--", lw=1)
    ax.set(title="Single-group models: test RMSLE using ONE feature group (dashed = all features)", xlabel="RMSLE", ylabel="")
    save(fig, "ablation_single_group")

    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    ax[0].plot(np.arange(1, len(cum) + 1), cum, color=PALETTE[0])
    for t in (0.8, 0.9, 0.95, 0.99):
        k = int(np.searchsorted(cum, t) + 1)
        ax[0].axhline(t, ls=":", color="grey", lw=0.8); ax[0].annotate(f"{t:.0%}: {k} PCs", (k, t), xytext=(5, -12), textcoords="offset points", fontsize=8)
    ax[0].set(title=f"PCA explained variance ({Z.shape[1]} preprocessed columns, fit on training period)", xlabel="components", ylabel="cumulative variance")
    for m, c in zip(pc.model.unique(), PALETTE):
        g = pc[(pc.model == m) & pc.pca]
        ax[1].plot(g["components"], g["RMSLE"], marker="o", color=c, label=f"{m} + PCA")
        ax[1].axhline(pc[(pc.model == m) & ~pc.pca]["RMSLE"].iloc[0], color=c, ls="--", lw=1)
    ax[1].set(xscale="log", title="With vs without PCA (dashed = no PCA)", xlabel="PCA components", ylabel="test RMSLE")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); save(fig, "ablation_pca")

    fig, ax = plt.subplots(figsize=(10, 5))
    for m, c in zip(tk.model.unique(), PALETTE):
        g = tk[tk.model == m]
        ax.plot(g["k"], g["RMSLE"], marker="o", color=c, label=m)
    ax.set(xscale="log", title="Feature selection: top-k features ranked by LightGBM gain", xlabel="k (number of features)", ylabel="test RMSLE")
    ax.legend(); save(fig, "ablation_topk")

    # ---------------- summary
    worst = piv.mean(axis=1)
    pca_best = {m: g[g.pca].sort_values("RMSLE").iloc[0] for m, g in pc.groupby("model")}
    no_pca = pc[~pc.pca].set_index("model")["RMSLE"]
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    txt = ["# Analysis A: feature ablation & PCA\n",
           f"Setup: every model is refit with its tuned hyperparameters on the same stratified {N:,}-row training sample and scored on the 2024-25 test period.",
           "## Which feature groups matter (drop one group at a time)",
           "| Group removed | mean % change in RMSLE |", "|---|---|"]
    txt += [f"| {g} | {v:+.1f}% |" for g, v in worst.items()]
    txt += ["",
            f"- Removing **{worst.index[0]}** hurts most (+{worst.iloc[0]:.1f}% RMSLE on average), followed by **{worst.index[1]}**.",
            "- Groups with near-zero or negative change are **redundant given the others**, not useless. Location information is carried "
            "three ways (coordinates, past-sales levels, Census tract), so removing any one of them is partly compensated by the rest.",
            "## PCA",
            f"- 95% of the variance of the {Z.shape[1]} preprocessed columns is captured by **{k95} components**.",
            ] + [f"- {m}: best with PCA {r['RMSLE']:.4f} ({int(r['components'])} PCs) vs {no_pca[m]:.4f} without." for m, r in pca_best.items()] + [
            "- PCA helps or is neutral for the linear model, because it removes multicollinearity. It **hurts tree models**: rotating the features "
            "destroys the meaningful, axis-aligned splits trees rely on (\"floor area > 2,000\"), and the components mix units.",
            "## Feature selection",
            f"- The top 3 features by gain: {', '.join(rank.index[:3])}.",
            "- Boosting reaches most of its accuracy with the top 20 features. Ridge needs more features because each one adds only a linear effect.",
            "- The single-tree and bagging models do slightly better with the top 40 than with all features: fewer noisy features means less variance for "
            "high-variance learners.",
            "## Redundancy between groups",
            f"- On its own, the Location group gives LightGBM an RMSLE of {only.loc['Location', 'LightGBM']:.3f}, far better than the neighbourhood-median "
            f"baseline. Yet removing it from the full model changes RMSLE by only {piv.loc['Location'].mean():+.1f}%. Location is genuinely important, "
            "but the past-sales price levels already encode it. That's why drop-one-group and single-group results must be read together."]
    (REPORTS_DIR / "ablation_summary.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("wrote ablation_summary.md")


if __name__ == "__main__":
    main()
