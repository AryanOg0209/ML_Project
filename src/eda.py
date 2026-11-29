"""Exploratory Data Analysis: figures in reports/figures/eda_*.png, summary in reports/eda_summary.md.

Run: python -m src.eda
"""
import numpy as np
import pandas as pd

from src.config import REPORTS_DIR
from src.data import ORDINAL_MAPS, TARGET, featurize, load_raw, remove_outliers
from src.plotting import plt, save, sns


def main():
    raw = load_raw()
    lines = ["# EDA summary — Ames Housing\n"]
    lines.append(f"- Raw shape: **{raw.shape[0]} rows × {raw.shape[1]} columns**")
    num_raw = raw.select_dtypes("number").columns.drop(["Order", "PID", TARGET])
    cat_raw = raw.select_dtypes(exclude="number").columns
    lines.append(f"- Numeric predictors: {len(num_raw)}, categorical predictors: {len(cat_raw)}")
    y = raw[TARGET]
    lines.append(f"- Target `SalePrice`: mean ${y.mean():,.0f}, median ${y.median():,.0f}, "
                 f"min ${y.min():,.0f}, max ${y.max():,.0f}, skew {y.skew():.2f} "
                 f"(log skew {np.log1p(y).skew():.2f})")

    # 1. Target distribution, raw vs log
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    sns.histplot(y, bins=50, kde=True, ax=ax[0])
    ax[0].set(title=f"SalePrice (skew {y.skew():.2f})", xlabel="USD")
    sns.histplot(np.log1p(y), bins=50, kde=True, ax=ax[1], color="#3aa57a")
    ax[1].set(title=f"log(1+SalePrice) (skew {np.log1p(y).skew():.2f})", xlabel="log USD")
    save(fig, "eda_target_distribution")

    # 2. Missing values
    na = raw.isna().mean().sort_values(ascending=False)
    na = na[na > 0] * 100
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(x=na.values, y=na.index, ax=ax, color="#c4455a")
    ax.set(title="Missing values by column (% of rows)", xlabel="% missing", ylabel="")
    for i, v in enumerate(na.values):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
    save(fig, "eda_missing_values")
    lines.append(f"- **{len(na)} columns have missing values.** Most (Pool QC {na['PoolQC']:.0f}%, "
                 f"Misc Feature, Alley, Fence, Fireplace Qu, Garage*, Bsmt*) mean *the house has no such "
                 f"feature*, so they become 'None' or 0. `Lot Frontage` "
                 f"({na['LotFrontage']:.0f}%) is truly unknown, so it's imputed with the training median.")

    # 3. Correlation with target (numeric, after featurization)
    clean = remove_outliers(raw)
    X = featurize(clean)
    num = X.select_dtypes("number")
    corr = num.corrwith(np.log1p(clean[TARGET])).sort_values()
    top = pd.concat([corr.head(6), corr.tail(14)])
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(top.index, top.values, color=["#c4455a" if v < 0 else "#2a6fdb" for v in top.values])
    ax.set(title="Pearson correlation with log(SalePrice) (engineered features included)",
           xlabel="r")
    save(fig, "eda_target_correlation")
    lines.append("- Strongest numeric correlates of log price: " +
                 ", ".join(f"`{k}` ({v:.2f})" for k, v in corr.tail(6)[::-1].items()))

    # 4. Heatmap among top correlated features
    cols = corr.abs().sort_values(ascending=False).head(14).index
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(num[cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                ax=ax, annot_kws={"size": 7}, cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation among the 14 most price-related features (multicollinearity check)")
    save(fig, "eda_correlation_heatmap")

    # 5. Key relationships
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    out = raw["GrLivArea"] > 4000
    ax[0, 0].scatter(raw.loc[~out, "GrLivArea"], y[~out], s=6, alpha=0.4)
    ax[0, 0].scatter(raw.loc[out, "GrLivArea"], y[out], s=40, c="#c4455a", label="removed outliers")
    ax[0, 0].set(title="Living area vs price", xlabel="Gr Liv Area (sq ft)", ylabel="SalePrice")
    ax[0, 0].legend()
    sns.boxplot(x=raw["OverallQual"], y=y, ax=ax[0, 1], color="#2a6fdb", fliersize=2)
    ax[0, 1].set(title="Overall quality vs price", ylabel="SalePrice")
    ax[1, 0].scatter(raw["YearBuilt"], y, s=6, alpha=0.4, c="#3aa57a")
    ax[1, 0].set(title="Year built vs price", xlabel="YearBuilt", ylabel="SalePrice")
    order = raw.groupby("Neighborhood")[TARGET].median().sort_values().index
    sns.boxplot(x=raw["Neighborhood"], y=y, order=order, ax=ax[1, 1], color="#e8833a", fliersize=1)
    ax[1, 1].tick_params(axis="x", rotation=90, labelsize=7)
    ax[1, 1].set(title="Neighbourhood vs price (sorted by median)", ylabel="SalePrice")
    fig.tight_layout()
    save(fig, "eda_key_relationships")
    lines.append(f"- **Outliers:** {out.sum()} houses have more than 4,000 sq ft of living area. Several are "
                 "partial sales at very low prices, so they're removed (recommended by De Cock, 2011).")

    # 6. Numeric distributions (skew)
    skew = num.skew().abs().sort_values(ascending=False)
    lines.append("- Most skewed numeric features: " +
                 ", ".join(f"`{k}` ({v:.1f})" for k, v in skew.head(5).items()) +
                 ". Tree models don't care about skew. Linear models get standardized inputs.")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for a, c in zip(axes.ravel(), ["GrLivArea", "TotalSF", "LotArea", "GarageArea",
                                    "HouseAge", "TotalBath", "OverallQual", "MasVnrArea"]):
        sns.histplot(num[c], bins=40, ax=a)
        a.set(title=f"{c} (skew {num[c].skew():.1f})", xlabel="")
    fig.tight_layout()
    save(fig, "eda_feature_distributions")

    # 7. Categorical cardinality
    card = raw[cat_raw].nunique().sort_values(ascending=False)
    lines.append(f"- Categorical cardinality ranges from {card.min()} to {card.max()} "
                 f"(`{card.idxmax()}`). We one-hot encode them and group levels with fewer than 10 rows "
                 "into an 'infrequent' bucket.")
    lines.append(f"- {len(ORDINAL_MAPS)} ordinal quality/condition scales (Ex > Gd > TA > Fa > Po) are mapped to integers "
                 "to keep their order.")

    # 8. Sale condition
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.boxplot(x=raw["SaleCondition"], y=y, ax=ax, color="#8a63c9", fliersize=2)
    ax.set(title="Sale condition vs price", ylabel="SalePrice")
    save(fig, "eda_sale_condition")

    lines.append(f"\n**After cleaning:** {X.shape[0]} rows × {X.shape[1]} features "
                 f"({X.select_dtypes('number').shape[1]} numeric, "
                 f"{X.select_dtypes(exclude='number').shape[1]} categorical). "
                 "Stratified 80/20 split by price quintile.")
    (REPORTS_DIR / "eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
