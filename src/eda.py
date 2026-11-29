"""Exploratory data analysis: distributions, geography, seasonality, correlations, VIF.

Run: python -m src.eda      -> reports/figures/eda_*.png + reports/eda_summary.md
"""
import numpy as np
import pandas as pd

from src.config import REPORTS_DIR
from src.features import FEATURES, NUMERIC, load_dataset
from src.plotting import PALETTE, plt, save, sns

TYPE_COL = {"House": PALETTE[2], "Condo": PALETTE[0], "Co-op": PALETTE[1]}


def main():
    d = load_dataset()
    d["price"] = d["sale_price"]
    out = ["# Exploratory data analysis\n"]

    # 1. target distribution
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ax[0].hist(d["price"].clip(upper=5e6), bins=100, color=PALETTE[0])
    ax[0].set(title=f"Sale price (clipped at $5M), skew = {d['price'].skew():.1f}", xlabel="USD")
    for t, g in d.groupby("ptype"):
        sns.kdeplot(np.log10(g["price"]), ax=ax[1], label=t, color=TYPE_COL[t], fill=True, alpha=0.2)
    ax[1].set(title=f"log10 price by type, skew = {np.log(d['price']).skew():.2f}", xlabel="log10(USD)")
    ax[1].legend()
    sns.boxplot(data=d, x="borough_name", y=np.log10(d["price"]), hue="ptype", ax=ax[2], palette=TYPE_COL,
                fliersize=0.5)
    ax[2].set(title="log10 price by borough and type", xlabel="", ylabel="log10(USD)")
    fig.tight_layout(); save(fig, "eda_target_distribution")

    # 2. geography
    s = d.sample(60_000, random_state=0)
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    sc = ax[0].scatter(s["longitude"], s["latitude"], c=np.log10(s["price"]), s=1.5, cmap="viridis", vmin=5.2, vmax=6.6)
    ax[0].set(title="Sale price across NYC (60k sales)", xticks=[], yticks=[]); ax[0].set_aspect(1.3)
    plt.colorbar(sc, ax=ax[0], label="log10 price", shrink=0.7)
    hs = s[s["ptype"] == "House"].dropna(subset=["gross_square_feet"])
    sc = ax[1].scatter(hs["longitude"], hs["latitude"], c=np.log10(hs["price"] / hs["gross_square_feet"]), s=1.5,
                       cmap="magma", vmin=1.9, vmax=3.2)
    ax[1].set(title="Houses: price per sq ft", xticks=[], yticks=[]); ax[1].set_aspect(1.3)
    plt.colorbar(sc, ax=ax[1], label="log10 $/sq ft", shrink=0.7)
    fig.tight_layout(); save(fig, "eda_geographic")

    # 3. seasonality + time
    m = d.groupby("sale_month").agg(n=("price", "size"), med=("price", "median"))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    ax[0].bar(m.index, m["n"] / d["sale_year"].nunique(), color=PALETTE[0]); ax[0].set(title="Average sales per calendar month", xlabel="month")
    for t, g in d.groupby("ptype"):
        mm = g.groupby("sale_month")["price"].median()
        ax[1].plot(mm.index, mm / mm.mean(), marker="o", label=t, color=TYPE_COL[t])
    ax[1].set(title="Seasonal price index (median / annual mean)", xlabel="month"); ax[1].legend()
    fig.tight_layout(); save(fig, "eda_seasonality")

    # 4. key relationships
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
    h = d[d["ptype"] == "House"].sample(30_000, random_state=1)
    ax[0].hexbin(np.log10(h["gross_square_feet"]), np.log10(h["price"]), gridsize=50, cmap="Blues", mincnt=1)
    ax[0].set(title="Houses: floor area vs price", xlabel="log10 sq ft", ylabel="log10 price")
    for a, col, t in [(ax[1], "dist_midtown_km", "Distance to Midtown (km)"), (ax[2], "acs_median_income", "Tract median income"),
                      (ax[3], "building_age", "Building age (years)")]:
        b = pd.qcut(d[col], 20, duplicates="drop")
        for tp, g in d.groupby("ptype"):
            gm = g.groupby(b.loc[g.index], observed=True)["logp"].median()
            a.plot([iv.mid for iv in gm.index], gm.values, marker=".", label=tp, color=TYPE_COL[tp])
        a.set(title=t, ylabel="median log price"); a.legend(fontsize=8)
    fig.tight_layout(); save(fig, "eda_key_relationships")

    # 5. correlation + multicollinearity
    num = [c for c in NUMERIC if d[c].notna().mean() > 0.9 and d[c].nunique() > 2]
    tr = d[d["sale_date"] < "2023-01-01"]
    corr_t = tr[num].corrwith(tr["logp"]).dropna().sort_values()
    fig, ax = plt.subplots(figsize=(8, 13))
    corr_t.plot.barh(ax=ax, color=[PALETTE[3] if v < 0 else PALETTE[0] for v in corr_t])
    ax.set(title="Correlation with log price (training period)")
    save(fig, "eda_target_correlation")
    top = corr_t.abs().sort_values(ascending=False).head(22).index
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(tr[top].corr(), cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot=True, fmt=".1f", annot_kws={"size": 7})
    ax.set(title="Correlation among the 22 most target-correlated features")
    save(fig, "eda_correlation_heatmap")

    vs = tr[num].sample(30_000, random_state=0)
    vs = vs.fillna(vs.median())
    # VIF_i = i-th diagonal element of the inverse correlation matrix
    vif = pd.Series(np.diag(np.linalg.pinv(vs.corr().values)), index=num).sort_values(ascending=False)
    vif.to_csv(REPORTS_DIR / "vif.csv", header=["VIF"])
    fig, ax = plt.subplots(figsize=(8, 7))
    vif.head(20).clip(upper=200).iloc[::-1].plot.barh(ax=ax, color=PALETTE[4])
    ax.axvline(10, color="k", ls="--", lw=1); ax.set(title="Variance inflation factor, top 20 (clipped at 200)", xlabel="VIF")
    save(fig, "eda_vif")

    # summary
    yr = d.groupby("sale_year")["price"].median()
    out += [
        "## The data",
        f"- **{len(d):,} residential sales**, {d['sale_date'].min():%b %Y} to {d['sale_date'].max():%b %Y}, all 5 boroughs. "
        f"{(d['ptype']=='House').mean():.0%} houses (1-3 family), {(d['ptype']=='Condo').mean():.0%} condos, {(d['ptype']=='Co-op').mean():.0%} co-ops.",
        f"- **Target:** sale price. Skew {d['price'].skew():.1f} on the raw scale, {np.log(d['price']).skew():.2f} after a log. "
        "We model log price so errors are relative, and report metrics in dollars too.",
        f"- Median price rose from ${yr.iloc[0]:,.0f} ({yr.index[0]}) to ${yr.iloc[-1]:,.0f} ({yr.index[-1]}), "
        "with a COVID volume collapse in Q2 2020 and a 2021 boom.",
        "## Key patterns",
        f"- **Location dominates:** the strongest single correlate is the past-sales neighbourhood level (r = {corr_t.abs().max():.2f}). "
        "Price falls with distance to Midtown and rises with tract income and degree share.",
        "- **Property type matters:** co-ops trade far below condos in the same area. Co-ops are shares in a corporation, often with income caps and sublet rules.",
        "- **Seasonality is mild:** volume peaks in summer, and prices vary by only a few percent across the year.",
        f"- **Multicollinearity:** {int((vif > 10).sum())} features have VIF > 10. Building areas and unit counts move together, as do the three price levels "
        "(borough, neighbourhood, zip). Ridge handles this with its L2 penalty, PCA removes it by construction, and trees are unaffected "
        "for prediction but split importance between correlated features. That's why we read importance by feature group.",
        "## Missingness is informative, not random",
        "- Unit floor area is **never** recorded for co-ops and condos (100% missing), but is for 99% of houses. We don't impute it "
        "for apartments. A missing indicator marks it, and the building's average unit size from PLUTO stands in.",
        "- Unit counts stop being recorded for co-ops from 2019, a registry change, so their missingness depends on the year.",
        "- 82% of sales have no earlier sale in the data. That's expected, because most units sell less than once a decade.",
    ]
    (REPORTS_DIR / "eda_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote eda_summary.md")


if __name__ == "__main__":
    main()
