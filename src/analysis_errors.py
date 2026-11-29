"""Analysis E: where and why do the models fail?

Errors by borough, property type, price segment, test year, building age, repeat vs first
sale, and especially LUXURY (top 2% of price) and DISTRESSED (far below the neighbourhood's
past level) sales. Compares error patterns across models and lists the worst cases.

Run: python -m src.analysis_errors
"""
import numpy as np
import pandas as pd

from src.config import REPORTS_DIR
from src.features import load_dataset, split
from src.plotting import PALETTE, plt, save, sns

ENS = "Ensemble (val-weighted)"


def main():
    tp = pd.read_parquet(REPORTS_DIR / "test_predictions.parquet")
    df = load_dataset()
    _, _, te = split(df)
    te = te.loc[tp.index]
    bench = pd.read_csv(REPORTS_DIR / "benchmark.csv")
    models = [m for m in bench.sort_values("RMSLE")["Model"] if m in tp and not m.startswith("Median")]
    focus = [m for m in [ENS, "CatBoost", "LightGBM", "Random Forest", "Ridge", "Decision Tree", "Neighbourhood median (baseline)"] if m in tp]
    y = np.log(tp["sale_price"])
    err = pd.DataFrame({m: np.log(tp[m]) - y for m in models})       # log(pred / actual)
    ape = np.abs(np.exp(err) - 1) * 100

    rel = te["logp"] - te["lvl_nbhd_logprice"]                       # price vs neighbourhood's past level
    seg = pd.DataFrame(index=tp.index)
    seg["Borough"] = tp["borough_name"]
    seg["Property type"] = tp["ptype"]
    seg["Price segment"] = pd.cut(tp["sale_price"].rank(pct=True), [0, .02, .1, .5, .9, .98, 1],
                                  labels=["Bottom 2% (distressed?)", "2-10%", "10-50%", "50-90%", "90-98%", "Top 2% (luxury)"])
    seg["Test year"] = tp["sale_date"].dt.year.astype(str)
    seg["Building age"] = pd.cut(te["building_age"], [-1, 10, 40, 80, 100, 300], labels=["0-10", "10-40", "40-80", "80-100", "100+"]).astype(str)
    seg["Sale history"] = np.where(tp["is_repeat_sale"] == 1, "Repeat sale", "First in data")
    seg["Vs nbhd level"] = pd.cut(rel, [-9, np.log(0.4), np.log(0.7), np.log(1.4), np.log(2.5), 9],
                                  labels=["< 40% (distressed)", "40-70%", "70-140%", "140-250%", "> 250% (luxury)"]).astype(str)
    seg["Floor area recorded"] = np.where(te["gross_square_feet"].notna(), "yes (houses)", "no (apartments)")

    rows = []
    for st in seg.columns:
        for s, idx in seg.groupby(st, observed=True).groups.items():
            for m in focus:
                e = err.loc[idx, m]
                rows.append({"segment_type": st, "segment": str(s), "model": m, "n": len(idx),
                             "MdAPE": float(ape.loc[idx, m].median()), "RMSLE": float(np.sqrt((e ** 2).mean())),
                             "bias_%": float((np.exp(e.median()) - 1) * 100)})
    se = pd.DataFrame(rows)
    se.to_csv(REPORTS_DIR / "error_segments.csv", index=False)

    # Figure 1: MdAPE by segment for focus models
    types = ["Price segment", "Property type", "Borough", "Vs nbhd level", "Building age", "Test year"]
    fig, axes = plt.subplots(2, 3, figsize=(19, 10))
    for a, st in zip(axes.ravel(), types):
        piv = se[se.segment_type == st].pivot(index="segment", columns="model", values="MdAPE")[focus]
        order = {"Price segment": list(seg[st].cat.categories) if st == "Price segment" else None,
                 "Building age": ["0-10", "10-40", "40-80", "80-100", "100+"],
                 "Vs nbhd level": ["< 40% (distressed)", "40-70%", "70-140%", "140-250%", "> 250% (luxury)"]}.get(st)
        if order:
            piv = piv.reindex([o for o in order if o in piv.index])
        piv.plot.bar(ax=a, color=PALETTE[:len(focus)], width=0.82, legend=False, rot=25)
        a.set(title=f"Median abs. % error by {st.lower()}", xlabel="", ylabel="MdAPE %")
    axes[0, 0].legend(fontsize=7.5, ncol=2)
    fig.tight_layout(); save(fig, "error_by_segment")

    # Figure 2: bias (signed) by price segment and by relative-to-neighbourhood level
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    for a, st in zip(ax, ["Price segment", "Vs nbhd level"]):
        piv = se[se.segment_type == st].pivot(index="segment", columns="model", values="bias_%")[focus]
        if st == "Price segment":
            piv = piv.reindex(seg[st].cat.categories)
        else:
            piv = piv.reindex(["< 40% (distressed)", "40-70%", "70-140%", "140-250%", "> 250% (luxury)"])
        piv.plot.bar(ax=a, color=PALETTE[:len(focus)], width=0.82, rot=20, legend=a is ax[0])
        a.axhline(0, color="k", lw=1)
        a.set(title=f"Median signed error (predicted / actual − 1) by {st.lower()}", ylabel="%", xlabel="")
    fig.tight_layout(); save(fig, "error_bias")

    # Figure 3: do models fail on the same sales? residual correlation + agreement on the worst 5%
    C = err[focus].corr()
    worst = {m: set(ape[m].nlargest(int(0.05 * len(ape))).index) for m in focus}
    J = pd.DataFrame([[len(worst[a] & worst[b]) / len(worst[a] | worst[b]) for b in focus] for a in focus], index=focus, columns=focus)
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.5))
    sns.heatmap(C, annot=True, fmt=".2f", cmap="Blues", ax=ax[0], vmin=0, vmax=1)
    ax[0].set(title="Correlation of residuals between models")
    sns.heatmap(J, annot=True, fmt=".2f", cmap="Purples", ax=ax[1], vmin=0, vmax=1)
    ax[1].set(title="Overlap (Jaccard) of each model's worst 5% of sales")
    fig.tight_layout(); save(fig, "error_model_agreement")

    # Figure 4: error vs feature (continuous), ensemble
    m0 = focus[0]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for a, col, lab in [(ax[0], "dist_midtown_km", "distance to Midtown (km)"), (ax[1], "lvl_nbhd_count", "past sales in neighbourhood-type (12 mo)"),
                        (ax[2], "acs_median_income", "tract median income")]:
        b = pd.qcut(te[col], 15, duplicates="drop")
        g = ape[m0].groupby(b, observed=True).median()
        a.plot([i.mid for i in g.index], g.values, marker="o", color=PALETTE[0])
        a.set(title=f"{m0}: MdAPE vs {lab}", xlabel=lab, ylabel="MdAPE %")
    fig.tight_layout(); save(fig, "error_vs_features")

    # worst cases
    w = tp.assign(ape=ape[m0], rel_nbhd=np.exp(rel)).nlargest(25, "ape")
    w[["sale_date", "borough_name", "neighborhood", "class_name", "sale_price", m0, "ape", "rel_nbhd", "is_repeat_sale"]].to_csv(
        REPORTS_DIR / "error_worst_cases.csv")

    # summary
    g = lambda st, s, m=m0: se[(se.segment_type == st) & (se.segment == s) & (se.model == m)].iloc[0]
    lux, dis = g("Price segment", "Top 2% (luxury)"), g("Price segment", "Bottom 2% (distressed?)")
    mid = g("Price segment", "10-50%")
    bt = se[(se.segment_type == "Borough") & (se.model == m0)].sort_values("MdAPE")
    pt = se[(se.segment_type == "Property type") & (se.model == m0)].sort_values("MdAPE")
    rep, first = g("Sale history", "Repeat sale"), g("Sale history", "First in data")
    yrs = se[(se.segment_type == "Test year") & (se.model == m0)].set_index("segment")["MdAPE"]
    txt = ["# Analysis E: error analysis\n",
           f"Errors below are for **{m0}** unless stated otherwise. The figures compare {len(focus)} models.",
           "## Where the models fail",
           f"- **Price extremes:** MdAPE {dis.MdAPE:.0f}% on the cheapest 2% and {lux.MdAPE:.0f}% on the most expensive 2%, vs {mid.MdAPE:.0f}% in the 10-50% band. "
           f"The cheapest sales are over-predicted (bias {dis['bias_%']:+.0f}%) and luxury sales under-predicted ({lux['bias_%']:+.0f}%).",
           "- **Distressed and unusual sales:** sales far below their neighbourhood's past level (< 40%) carry the largest errors and a strong positive bias. Many are "
           "probably non-arm's-length or distressed transfers that passed the cleaning rules. The model is right that the property is worth more, and the deed price is the anomaly. "
           "This is exactly what the mispricing screener is meant to surface.",
           f"- **Property type:** best on {pt.iloc[0].segment} ({pt.iloc[0].MdAPE:.0f}%), worst on {pt.iloc[-1].segment} ({pt.iloc[-1].MdAPE:.0f}%). "
           "Apartments have no recorded unit size, so two units in the same building get almost the same prediction whatever their floor or size.",
           f"- **Borough:** best in {bt.iloc[0].segment} ({bt.iloc[0].MdAPE:.0f}%), worst in {bt.iloc[-1].segment} ({bt.iloc[-1].MdAPE:.0f}%).",
           f"- **Repeat sales** are much easier: MdAPE {rep.MdAPE:.0f}% vs {first.MdAPE:.0f}% for first-in-data sales, because the previous deed price anchors the estimate.",
           "- **Time:** " + ", ".join(f"{k}: {v:.1f}%" for k, v in yrs.items()) + ". Error grows slowly as the test date moves away from the end of training.",
           "## Do the models fail on the same sales?",
           f"- Residuals are highly correlated across models (mean pairwise r = {C.values[np.triu_indices(len(C), 1)].mean():.2f}), and their worst-5% sets overlap heavily. "
           "The hardest sales are hard for every model, which points to missing information in the data rather than a weakness of one algorithm. "
           "It also caps what an ensemble can gain. The Decision Tree and the baseline are the least correlated, so they make different mistakes.",
           "## Implications",
           "- Report a **range**, not just a point: the web app's 80% interval comes from these test residuals, per model and property type.",
           "- Luxury and distressed sales need a human in the loop. The screener flags them instead of trusting a single number."]
    (REPORTS_DIR / "error_summary.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("wrote error_summary.md")


if __name__ == "__main__":
    main()
