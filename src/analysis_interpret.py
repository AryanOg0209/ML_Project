"""Analysis F: model interpretability & explainability, across models.

  F1. Permutation importance (model-agnostic, on the test set) for ALL 9 models.
  F2. SHAP (TreeExplainer / LinearExplainer): global importance compared across models,
      plus a beeswarm for the best model.
  F3. Local explanations: SHAP waterfall for a cheap and an expensive house.
  F4. Partial dependence + ICE in RAW feature space (engineered features recomputed),
      i.e. "how does the predicted price change as X changes?"

Run: python -m src.analysis_interpret
"""
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from src.artifacts import load_meta, load_model, raw_partial_dependence
from src.config import RANDOM_STATE, REPORTS_DIR
from src.data import get_data
from src.models import MODEL_SPECS
from src.plotting import PALETTE, plt, save, sns

SHAP_MODELS = ["Ridge (baseline)", "Decision Tree", "Random Forest", "Gradient Boosting",
               "XGBoost", "LightGBM", "CatBoost"]


def to_original(names, num_cols, cat_cols):
    """Map transformed column names (e.g. 'Neighborhood_NoRidge') back to the original feature."""
    out = []
    for n in names:
        if n in num_cols:
            out.append(n)
        else:
            out.append(next((c for c in sorted(cat_cols, key=len, reverse=True) if n.startswith(c + "_")), n))
    return out


def shap_values(name, pipe, X_bg, X_explain):
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Zb, Ze = prep.transform(X_bg), prep.transform(X_explain)
    if name.startswith("Ridge"):
        ex = shap.LinearExplainer(model, Zb)
    else:
        ex = shap.TreeExplainer(model)
    sv = ex(Ze)
    sv.feature_names = list(prep.get_feature_names_out())
    return sv


def main():
    X_tr, X_te, y_tr, y_te, raw = get_data()
    meta = load_meta()
    num_cols, cat_cols = meta["num_cols"], meta["cat_cols"]
    best = meta["best_model"]
    models = list(MODEL_SPECS)
    lines = ["# Analysis F — Interpretability findings\n"]

    # ---- F1 permutation importance (original features, model-agnostic)
    perm = {}
    for m in models:
        r = permutation_importance(load_model(m), X_te, y_te, n_repeats=5, random_state=RANDOM_STATE,
                                   scoring="neg_root_mean_squared_error", n_jobs=-1)
        perm[m] = pd.Series(r.importances_mean, index=X_te.columns)
        print(f"  permutation importance: {m}")
    perm = pd.DataFrame(perm)
    perm.to_csv(REPORTS_DIR / "permutation_importance.csv")
    top = perm.rank(ascending=False).mean(axis=1).sort_values().head(15).index
    norm = perm.loc[top] / perm.max()
    fig, ax = plt.subplots(figsize=(13, 7))
    sns.heatmap(norm, annot=perm.loc[top] * 1000, fmt=".0f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "importance / model's max"}, annot_kws={"size": 7})
    ax.set(title="F1 · Permutation importance (increase in test RMSLE ×1000 when the feature is shuffled)\n"
                 "15 features with the best average rank across all 9 models", ylabel="", xlabel="")
    ax.tick_params(axis="x", rotation=25)
    save(fig, "interp_permutation_importance")
    rank_corr = perm.corr(method="spearman")
    lines.append("- **F1 Permutation importance:** the top features by average rank are " +
                 ", ".join(f"`{f}`" for f in top[:6]) +
                 f". Average Spearman agreement of importance rankings between models: "
                 f"{rank_corr.values[np.triu_indices(len(models), 1)].mean():.2f}.")

    # ---- F2 SHAP global, aggregated to original features
    rng = np.random.RandomState(RANDOM_STATE)
    bg = X_tr.iloc[rng.choice(len(X_tr), 200, replace=False)]
    agg, best_sv = {}, None
    for m in SHAP_MODELS:
        sv = shap_values(m, load_model(m), bg, X_te)
        orig = to_original(sv.feature_names, num_cols, cat_cols)
        agg[m] = pd.DataFrame(np.abs(sv.values), columns=orig).T.groupby(level=0).sum().T.mean()
        if m == best:
            best_sv = sv
        print(f"  SHAP: {m}")
    agg = pd.DataFrame(agg)
    agg.to_csv(REPORTS_DIR / "shap_importance.csv")
    share = agg / agg.sum()
    topf = share.mean(axis=1).sort_values(ascending=False).head(12).index
    fig, ax = plt.subplots(figsize=(13, 6))
    share.loc[topf[::-1]].plot.barh(ax=ax, width=0.85, color=PALETTE[:len(SHAP_MODELS)])
    ax.set(title="F2 · Share of total |SHAP| per feature (one-hot columns summed back to the original feature)",
           xlabel="share of mean |SHAP| (log-price units)")
    ax.legend(fontsize=8)
    save(fig, "interp_shap_compare")

    if best_sv is not None:
        plt.figure()
        shap.plots.beeswarm(best_sv, max_display=18, show=False)
        fig = plt.gcf(); fig.set_size_inches(10, 8)
        plt.title(f"F2 · SHAP beeswarm: {best} (test set, impact on log price)")
        save(fig, "interp_shap_beeswarm")

        # ---- F3 local waterfalls
        y = np.expm1(y_te.values)
        for tag, idx in [("cheap", int(np.argmin(y))), ("expensive", int(np.argmax(y)))]:
            plt.figure()
            shap.plots.waterfall(best_sv[idx], max_display=12, show=False)
            fig = plt.gcf(); fig.set_size_inches(10, 6.5)
            pred = np.expm1(best_sv[idx].base_values + best_sv[idx].values.sum())
            plt.title(f"F3 · Why {best} priced this {tag} house at ${pred:,.0f} (actual ${y[idx]:,.0f})")
            save(fig, f"interp_shap_waterfall_{tag}")
    lines.append("- **F2 SHAP:** top feature per model (share of total |SHAP|): " +
                 "; ".join(f"{m}: `{share[m].idxmax()}` ({share[m].max():.0%})" for m in SHAP_MODELS) +
                 f". Top-5 features hold {share.loc[topf[:5]].sum().min():.0%} to "
                 f"{share.loc[topf[:5]].sum().max():.0%} of total attribution, depending on the model. "
                 "The single Decision Tree concentrates the most on one feature. Ensembles and Ridge spread "
                 "attribution more widely.")

    # ---- F4 partial dependence + ICE in raw space
    raw_te = raw.loc[X_te.index]
    feats = {"OverallQual": np.arange(1, 11), "GrLivArea": np.linspace(600, 3500, 15),
             "YearBuilt": np.linspace(1880, 2010, 14), "GarageCars": np.arange(0, 5)}
    pd_models = ["CatBoost", "Random Forest", "Ridge (baseline)", "Decision Tree"]
    if best not in pd_models:
        pd_models.append(best)
    sample = raw_te.sample(60, random_state=RANDOM_STATE)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    pd_effect = {}
    for a, (f, grid) in zip(axes, feats.items()):
        for m, c in zip(pd_models, PALETTE):
            curves = raw_partial_dependence(load_model(m), sample, f, grid)
            pd_effect[(f, m)] = (curves.mean(axis=1)[0], curves.mean(axis=1)[-1])
            if m == best:
                a.plot(grid, curves, color=c, alpha=0.12, lw=0.7)  # ICE lines
            a.plot(grid, curves.mean(axis=1), color=c, lw=2.4, label=m)
        a.set(title=f"{f}", xlabel=f, ylabel="avg predicted price ($)")
        a.yaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"F4 · Partial dependence (thick) + ICE curves for {best} (thin): how the predicted price "
                 "responds as one input changes", fontweight="bold")
    fig.tight_layout()
    save(fig, "interp_partial_dependence")
    lines.append(f"- **F4 Partial dependence** (average predicted price from the lowest to the highest grid value, {best}):")
    for f, grid in feats.items():
        lo, hi = pd_effect[(f, best)]
        dt_lo, dt_hi = pd_effect[(f, "Decision Tree")]
        lines.append(f"  - `{f}` {grid[0]:g}→{grid[-1]:g}: ${lo:,.0f} → ${hi:,.0f} ({hi/lo-1:+.0%}); "
                     f"Decision Tree {dt_hi/dt_lo-1:+.0%}")
    lines.append("  - Quality and living area move the price the most. Changing `GarageCars` alone barely matters "
                 "because `GarageArea` (held fixed) already carries that information, which shows "
                 "correlated features sharing credit. The Decision Tree curves are coarse step functions and, for "
                 "quality and area, react much more strongly than the smoother ensembles.")
    (REPORTS_DIR / "interpret_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
