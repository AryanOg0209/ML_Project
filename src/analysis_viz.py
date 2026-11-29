"""Analysis B: data & prediction visualisation across models.

Predicted vs actual (incl. high-value), residual distributions, monthly predicted-vs-actual
through the test period, geographic residual map, and 2-D PCA class separation.

Run: python -m src.analysis_viz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import REPORTS_DIR
from src.features import FEATURES, build_preprocessor, load_dataset, split
from src.plotting import PALETTE, plt, save
from src.train import stratified_sample

ENS = "Ensemble (val-weighted)"


def main():
    tp = pd.read_parquet(REPORTS_DIR / "test_predictions.parquet")
    bench = pd.read_csv(REPORTS_DIR / "benchmark.csv")
    learned = bench[bench.Family != "Baseline"]["Model"].tolist()
    show = [m for m in [ENS, "CatBoost", "LightGBM", "Random Forest", "Ridge", "Decision Tree"] if m in tp]
    y = tp["sale_price"].values
    txt = ["# Analysis B: data & prediction visualisation\n"]

    # 1. predicted vs actual (log-log hexbin) for six models
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    lo, hi = 4.5, 7.6
    for a, m in zip(axes.ravel(), show):
        p = tp[m].values
        a.hexbin(np.log10(y), np.log10(p), gridsize=70, cmap="viridis", mincnt=1, bins="log", extent=(lo, hi, lo, hi))
        a.plot([lo, hi], [lo, hi], "r--", lw=1)
        r = bench.set_index("Model").loc[m]
        a.set(title=f"{m}\nRMSLE {r.RMSLE:.3f} · MdAPE {r['MdAPE_%']:.1f}%", xlabel="actual log10 price", ylabel="predicted log10 price",
              xlim=(lo, hi), ylim=(lo, hi))
    fig.suptitle("Predicted vs actual price, 2024-25 test sales (colour = density, log scale)", fontweight="bold")
    fig.tight_layout(); save(fig, "viz_pred_vs_actual")

    # 2. high-value focus: top 10% of true prices
    top = y >= np.quantile(y, 0.9)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for m, c in zip(show, PALETTE):
        ax[0].scatter(y[top] / 1e6, tp[m].values[top] / 1e6, s=3, alpha=0.25, color=c, label=m)
    mx = np.quantile(y[top], 0.99) / 1e6
    ax[0].plot([0, mx], [0, mx], "k--", lw=1); ax[0].set(xlim=(0, mx), ylim=(0, mx), xlabel="actual ($M)", ylabel="predicted ($M)",
                                                         title="High-value sales (top 10%): predicted vs actual")
    ax[0].legend(markerscale=4, fontsize=8)
    dec = pd.qcut(y, 10, labels=False)
    for m, c in zip(show, PALETTE):
        bias = pd.Series(np.log(tp[m].values / y)).groupby(dec).median()
        ax[1].plot(bias.index + 1, (np.exp(bias) - 1) * 100, marker="o", color=c, label=m)
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set(xlabel="true price decile (1 = cheapest)", ylabel="median (predicted / actual − 1), %",
              title="Bias by price decile: shrinkage towards the middle")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); save(fig, "viz_high_value")

    # 3. residual distributions per model
    fig, ax = plt.subplots(figsize=(11, 5))
    data = [np.log(tp[m].values / y) for m in learned if m in tp]
    ax.violinplot(data, showmedians=True, showextrema=False)
    ax.set_xticks(range(1, len(data) + 1)); ax.set_xticklabels([m for m in learned if m in tp], rotation=25, ha="right")
    ax.axhline(0, color="k", lw=1); ax.set(ylim=(-1.5, 1.5), ylabel="log(predicted / actual)", title="Residual distributions on the test period")
    save(fig, "viz_residuals")

    # 4. monthly predicted vs actual through the test period (drift)
    tp["month"] = tp["sale_date"].dt.to_period("M").dt.to_timestamp()
    g = tp.groupby(["month", "ptype"])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3), sharey=False)
    for a, pt in zip(ax, ["House", "Condo", "Co-op"]):
        act = g["sale_price"].median().xs(pt, level="ptype")
        a.plot(act.index, act / 1e3, color="k", lw=2.5, label="actual median")
        for m, c in zip(show[:3], PALETTE):
            pr = g[m].median().xs(pt, level="ptype")
            a.plot(pr.index, pr / 1e3, color=c, lw=1.6, label=m)
        a.set(title=f"{pt}: monthly median, actual vs predicted", ylabel="$k")
        a.tick_params(axis="x", rotation=30)
    ax[0].legend(fontsize=8)
    fig.tight_layout(); save(fig, "viz_temporal_drift")

    # 5. geographic residual map (ensemble)
    m0 = show[0]
    r = np.log(tp[m0] / tp["sale_price"])
    fig, ax = plt.subplots(figsize=(9, 9))
    sc = ax.scatter(tp["longitude"], tp["latitude"], c=r.clip(-0.6, 0.6), s=1.2, cmap="RdBu", vmin=-0.6, vmax=0.6)
    ax.set_aspect(1.3); ax.set(xticks=[], yticks=[], title=f"{m0}: log(predicted / actual) by location\nred = over-predicted, blue = under-predicted")
    plt.colorbar(sc, shrink=0.6)
    save(fig, "viz_residual_map")

    # 6. class separation in PCA space
    df = load_dataset()
    tr, _, _ = split(df)
    s = stratified_sample(tr, 15_000)
    Z = build_preprocessor().fit_transform(s[FEATURES])
    P = PCA(n_components=2, random_state=0).fit(Z)
    xy = P.transform(Z)
    band = pd.qcut(s["logp"], 4, labels=["Bottom 25%", "25-50%", "50-75%", "Top 25%"])
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for b, c in zip(band.cat.categories, ["#2563eb", "#22c55e", "#f59e0b", "#dc2626"]):
        k = band == b
        ax[0].scatter(xy[k, 0], xy[k, 1], s=3, alpha=0.4, color=c, label=b)
    ax[0].legend(markerscale=4); ax[0].set(title="PCA (2 components) coloured by price quartile", xlabel=f"PC1 ({P.explained_variance_ratio_[0]:.0%} var)", ylabel=f"PC2 ({P.explained_variance_ratio_[1]:.0%} var)")
    for t, c in zip(["House", "Condo", "Co-op"], [PALETTE[2], PALETTE[0], PALETTE[1]]):
        k = (s["ptype"] == t).values
        ax[1].scatter(xy[k, 0], xy[k, 1], s=3, alpha=0.4, color=c, label=t)
    ax[1].legend(markerscale=4); ax[1].set(title="Same projection coloured by property type", xlabel="PC1", ylabel="PC2")
    fig.tight_layout(); save(fig, "viz_class_separation")
    r1 = np.corrcoef(xy[:, 0], s["logp"])[0, 1]

    # summary
    b10 = {m: float((np.exp(pd.Series(np.log(tp[m].values / y)).groupby(dec).median()) - 1).iloc[[0, -1]].mul(100).round(1).tolist()[0]) for m in show}
    t10 = {m: float((np.exp(pd.Series(np.log(tp[m].values / y)).groupby(dec).median()) - 1).iloc[-1] * 100) for m in show}
    txt += ["## What the plots show",
            f"- Predicted vs actual tracks the diagonal for every model. The ensemble and boosters are tightest, and the Decision Tree is blocky (one value per leaf).",
            f"- **Shrinkage towards the middle:** the cheapest decile is over-predicted ({m0}: {b10[m0]:+.0f}%) and the most expensive is under-predicted "
            f"({t10[m0]:+.0f}%). Extremes are rare and partly driven by things the registry doesn't record (condition, views, distress), so every regression model pulls them "
            "towards the mean. This is the main valuation risk for luxury properties.",
            "- **Temporal drift:** monthly predicted medians follow the actual ones through 2024-25, even though the models were trained only to 2022. The lagged Case-Shiller "
            "and mortgage-rate features carry the market level forward.",
            "- **Geography of errors:** residuals cluster spatially, with over-prediction in parts of the outer boroughs and under-prediction in prime Manhattan and "
            "brownstone Brooklyn. That's a sign that finer location effects remain.",
            f"- **Class separation:** PC1 alone correlates r = {r1:.2f} with log price. "
            + ("The leading components mostly capture building scale and property type, not price: price quartiles overlap heavily in 2-D, and property types form "
               "the visible structure. Price depends on interactions (location x type x size) that no single linear direction captures, which is why trees beat Ridge "
               "and why PCA + Ridge needs many components." if abs(r1) < 0.5 else
               "Price quartiles form a gradient rather than clusters, which is why a linear model already gets far and trees, which model interactions, do better.")]
    (REPORTS_DIR / "viz_summary.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("wrote viz_summary.md")


if __name__ == "__main__":
    main()
