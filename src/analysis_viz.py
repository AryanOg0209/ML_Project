"""Analysis B: data & prediction visualisation across all models.

  B1. Class separation: 2-D PCA and t-SNE of the houses, coloured by price tier.
  B2. Predicted vs actual for every model.
  B3. Residual diagnostics: residual vs predicted, and residual distribution.
  B4. Error by price tier and by neighbourhood (where the models struggle).
  B5. Residual correlation between models (do they make the same mistakes?).

Run: python -m src.analysis_viz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.config import RANDOM_STATE, REPORTS_DIR
from src.data import build_preprocessor, get_data, split_columns
from src.models import MODEL_SPECS
from src.plotting import PALETTE, plt, save, sns

TIERS = ["Budget", "Lower-mid", "Mid", "Upper-mid", "Luxury"]


def main():
    X_tr, X_te, y_tr, y_te, raw = get_data()
    preds = pd.read_csv(REPORTS_DIR / "test_predictions.csv", index_col=0)
    models = list(MODEL_SPECS)
    y = preds["y_true"]
    lines = ["# Analysis B — Visualisation findings\n"]

    # ---- B1 class separation
    num, cat = split_columns(X_tr)
    Xall = pd.concat([X_tr, X_te])
    price = np.expm1(pd.concat([y_tr, y_te]))
    tier = pd.qcut(price, 5, labels=TIERS)
    Z = build_preprocessor(num, cat).fit(X_tr).transform(Xall)
    P = PCA(2, random_state=RANDOM_STATE).fit(Z)
    Z2 = P.transform(Z)
    T = TSNE(2, perplexity=40, random_state=RANDOM_STATE, init="pca").fit_transform(Z)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    cmap = dict(zip(TIERS, ["#2a6fdb", "#2fa3b5", "#3aa57a", "#e8833a", "#c4455a"]))
    for t in TIERS:
        m = (tier == t).values
        ax[0].scatter(Z2[m, 0], Z2[m, 1], s=5, alpha=0.5, c=cmap[t], label=t)
        ax[1].scatter(T[m, 0], T[m, 1], s=5, alpha=0.5, c=cmap[t], label=t)
    ax[0].set(title=f"B1 · PCA 2-D projection ({P.explained_variance_ratio_.sum():.0%} of variance)",
              xlabel="PC1", ylabel="PC2")
    ax[1].set(title="t-SNE projection (perplexity 40)", xticks=[], yticks=[])
    ax[0].legend(title="price tier", markerscale=3, fontsize=8)
    sc = ax[2].scatter(Z2[:, 0], np.log1p(price), c=Xall["OverallQual"], s=5, cmap="viridis", alpha=0.6)
    fig.colorbar(sc, ax=ax[2], label="OverallQual")
    r = np.corrcoef(Z2[:, 0], np.log1p(price))[0, 1]
    ax[2].set(title=f"PC1 vs log price (r = {r:.2f})", xlabel="PC1", ylabel="log price")
    fig.tight_layout()
    save(fig, "viz_class_separation")
    lines.append(f"- **B1:** PC1 alone correlates r={r:.2f} with log price. Price tiers form an ordered gradient "
                 "along PC1, so the main direction of variation in the data *is* house size and quality. "
                 "t-SNE shows Budget and Luxury clearly separated, with the middle tiers overlapping.")

    # ---- B2 predicted vs actual
    fig, axes = plt.subplots(3, 3, figsize=(15, 14))
    lim = [y.min() * 0.9, y.max() * 1.05]
    for a, m, c in zip(axes.ravel(), models, PALETTE * 2):
        a.scatter(y, preds[m], s=7, alpha=0.5, c=c)
        a.plot(lim, lim, "k--", lw=1)
        r2 = 1 - ((y - preds[m]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        a.set(title=f"{m}  (R²={r2:.3f})", xlim=lim, ylim=lim, xlabel="actual ($)", ylabel="predicted ($)")
        a.ticklabel_format(style="plain")
        a.xaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
        a.yaxis.set_major_formatter(lambda v, _: f"{v/1000:.0f}k")
    fig.suptitle("B2 · Predicted vs actual sale price on the test set (dashed = perfect prediction)",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "viz_pred_vs_actual")

    # ---- B3 residuals
    res = preds[models].sub(y, axis=0)  # + means over-prediction
    pct = res.div(y, axis=0) * 100
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for m, c in zip(["CatBoost", "Ridge (baseline)", "Random Forest", "Decision Tree"], PALETTE):
        ax[0].scatter(preds[m], pct[m], s=6, alpha=0.4, c=c, label=m)
        sns.kdeplot(pct[m], ax=ax[1], label=m, color=c, lw=1.6)
    ax[0].axhline(0, c="k", lw=1)
    ax[0].set(xlabel="predicted price ($)", ylabel="error (% of actual)",
              title="B3 · Residuals vs predicted (no funnel shape → log target fixed heteroscedasticity)",
              ylim=(-60, 60))
    ax[0].legend(markerscale=3, fontsize=8)
    ax[1].set(xlim=(-50, 50), xlabel="error (% of actual)", title="Residual distribution")
    ax[1].legend(fontsize=8)
    save(fig, "viz_residuals")

    # ---- B4 error by tier / neighbourhood
    tier_te = pd.qcut(y, 5, labels=TIERS)
    ape = pct.abs()
    by_tier = ape.groupby(tier_te, observed=True).mean()[models]
    nb = raw.loc[preds.index, "Neighborhood"]
    by_nb = ape.groupby(nb).mean()
    counts = pd.Series(nb).value_counts()
    by_nb = by_nb.loc[counts[counts >= 10].index]
    by_nb = by_nb.loc[by_nb.mean(axis=1).sort_values(ascending=False).index][models]
    fig, ax = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [1, 1.4]})
    sns.heatmap(by_tier, annot=True, fmt=".1f", cmap="OrRd", ax=ax[0], cbar_kws={"label": "MAPE %"})
    ax[0].set(title="B4 · Mean abs % error by actual price tier", ylabel="", xlabel="")
    ax[0].tick_params(axis="x", rotation=40)
    sns.heatmap(by_nb, annot=True, fmt=".0f", cmap="OrRd", ax=ax[1], cbar_kws={"label": "MAPE %"},
                annot_kws={"size": 7})
    ax[1].set(title="Mean abs % error by neighbourhood (≥10 test houses)", ylabel="", xlabel="")
    ax[1].tick_params(axis="x", rotation=40)
    fig.tight_layout()
    save(fig, "viz_error_by_segment")
    lines.append(f"- **B4:** errors are highest in the **{by_tier.mean(axis=1).idxmax()}** tier "
                 f"({by_tier.mean(axis=1).max():.1f}% average MAPE) and lowest in "
                 f"**{by_tier.mean(axis=1).idxmin()}** ({by_tier.mean(axis=1).min():.1f}%). "
                 f"The hardest neighbourhoods are {', '.join(by_nb.index[:3])}.")

    # ---- B5 residual correlation
    fig, ax = plt.subplots(figsize=(9, 7.5))
    rc = np.log(preds[models]).sub(np.log(y), axis=0).corr()
    sns.heatmap(rc, annot=True, fmt=".2f", cmap="mako_r", ax=ax, vmin=0.4, vmax=1)
    ax.set_title("B5 · Correlation of log-residuals between models\n(high = they make the same mistakes)")
    save(fig, "viz_residual_correlation")
    off = rc.where(~np.eye(len(rc), dtype=bool)).stack()
    lines.append(f"- **B5:** residuals are strongly correlated across models (median r={off.median():.2f}), "
                 f"so most errors come from houses that are hard for *every* model. "
                 f"The least similar pair is {off.idxmin()[0]} / {off.idxmin()[1]} (r={off.min():.2f}).")

    worst = ape.mean(axis=1).sort_values(ascending=False).head(10).index
    w = raw.loc[worst, ["Neighborhood", "GrLivArea", "OverallQual", "YearBuilt", "SaleCondition", "SalePrice"]].copy()
    w["mean_pred"] = preds.loc[worst, models].mean(axis=1).round(0)
    w["mean_APE_%"] = ape.loc[worst].mean(axis=1).round(1)
    w.to_csv(REPORTS_DIR / "hardest_houses.csv")
    lines.append(f"- The 10 hardest houses (saved to `reports/hardest_houses.csv`) include "
                 f"{(w.SaleCondition != 'Normal').sum()} non-normal sales (abnormal, family or partial). "
                 "These are prices the features can't explain.")
    (REPORTS_DIR / "viz_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
