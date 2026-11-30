"""Development-only EDA. These summaries do not fit preprocessing or models."""
import json

import numpy as np
import pandas as pd
from scipy import stats

from src.plotting import plt, sns


def write(frame, path, name, index=False):
    frame.to_csv(path / f"{name}.csv", index=index)


def save(figure, path, name):
    figure.savefig(path / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(figure)


def generate(dev, audit, inventory, selected, path):
    if not dev.sale_year.between(2019, 2022).all() or not inventory.sale_year.between(2019, 2022).all():
        raise PermissionError("Substantive EDA accepts development data only")
    data = dev.merge(inventory[["transaction_id", "sale_price", "bbl"]],
                     validate="one_to_one", on="transaction_id")
    if data.sale_price.isna().any():
        raise ValueError("Development EDA targets do not reconcile")
    data["retained"] = audit.primary_reason.isna().to_numpy()
    data["quarter"] = pd.to_datetime(data.sale_date).dt.quarter
    data["price_segment"] = pd.cut(data.sale_price, [0, 250000, 500000, 1000000, 2000000, np.inf])
    data["area_segment"] = pd.cut(data.bldgarea, [0, 1000, 2000, 3000, 5000, np.inf])
    data["age_segment"] = pd.cut(data.property_age, [-1, 10, 30, 60, 100, np.inf])
    data["snapshot_age_segment"] = pd.cut(data.snapshot_age_days, [-1,90,180,365,730,np.inf])
    groups = ["snapshot_age_segment", "sale_year", "quarter", "borough_name", "property_type", "release_id",
              "acs_vintage", "price_segment", "area_segment", "age_segment"]
    missing = data[selected].isna()
    for key in groups:
        values = data.groupby(key, observed=True, dropna=False)
        summary = values.agg(records=("sale_price","size"), retained=("retained","sum"),
                             median_sale_price=("sale_price","median"), mean_sale_price=("sale_price","mean"))
        summary["retention"] = summary.retained / summary.records
        write(summary, path, f"representativeness_{key}", index=True)
        write(missing.groupby(data[key], observed=True, dropna=False).mean().T,
              path, f"missingness_by_{key}", index=True)
    write(pd.DataFrame({"field": selected, "missing": missing.sum().to_numpy(),
                        "missing_fraction": missing.mean().to_numpy()}), path, "missingness")
    indicator = missing.astype("int64")
    write(indicator.T.dot(indicator), path, "missingness_cooccurrence", index=True)
    flags = audit.drop(columns="primary_reason").sum().rename("records").rename_axis("rule")
    write(flags.reset_index(), path, "quality_rule_counts")
    price = data.loc[data.retained, "sale_price"].to_numpy(dtype=float)
    if len(price) < 2 or np.any(price <= 0):
        raise ValueError("Expected positive development sale prices")
    transformed, power = stats.boxcox(price)
    targets = pd.DataFrame({"raw_usd": price, "log1p_usd": np.log1p(price), "box_cox": transformed})
    distribution = targets.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).T
    distribution["skewness"] = targets.skew()
    distribution["kurtosis_excess"] = targets.kurt()
    write(distribution, path, "target_transformations", index=True)
    (path / "boxcox_eda.json").write_text(json.dumps({"development_only_lambda": power}), encoding="utf-8")
    fig, axes = plt.subplots(1,3,figsize=(12,3))
    for ax, (name, values) in zip(axes, targets.items()):
        ax.hist(values, bins=55)
        ax.set(title=name, xlabel=name)
    fig.suptitle(f"Development 2019–2022 · {len(price):,} retained sales")
    save(fig, path, "target_distributions")
    num = data.loc[data.retained, selected].select_dtypes(include="number")
    write(num.describe(percentiles=[.01,.25,.5,.75,.99]).T, path, "numeric_summary", index=True)
    for method in ("pearson", "spearman"):
        corr = num.corr(method=method)
        write(corr, path, method, index=True)
        pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
        write(pairs[pairs.abs().ge(.9)].rename("correlation").rename_axis(["first","second"]).reset_index(),
              path, f"high_correlation_{method}")
    sample = num.dropna()
    if len(sample) > len(num.columns):
        scaled = (sample-sample.mean()) / sample.std(ddof=0).replace(0, np.nan)
        scaled = scaled.dropna(axis=1)
        values = scaled.to_numpy()
        singular = np.linalg.svd(values, compute_uv=False)
        rank = np.linalg.matrix_rank(values)
        summaries = {"complete_development_rows": len(sample), "columns": len(scaled.columns),
                     "rank": int(rank), "condition_number": float(singular[0]/singular[-1]) if singular[-1] else None}
        (path / "collinearity.json").write_text(json.dumps(summaries), encoding="utf-8")
        if rank == len(scaled.columns):
            write(pd.Series(np.diag(np.linalg.inv(np.corrcoef(values,rowvar=False))),
                            index=scaled.columns,name="vif").rename_axis("feature").reset_index(),path,"vif_complete_cases")
    iqr_rows = []
    for name, values in pd.concat([num.reset_index(drop=True), pd.Series(price, name="sale_price")],axis=1).items():
        lower, upper = values.quantile([.25,.75])
        iqr = upper-lower
        med = values.median()
        iqr_rows.append((name,lower,med,upper,(values-med).abs().median(),
                        int((values.lt(lower-1.5*iqr)|values.gt(upper+1.5*iqr)).sum())))
    write(pd.DataFrame(iqr_rows,columns=["feature","q1","median","q3","mad","iqr_flagged"]),path,"outlier_diagnostics")
    category_rows = []
    for name in selected:
        if name in num and name != "valuation_month":
            continue
        grouped = data.groupby(["sale_year",name], observed=True, dropna=False).sale_price.agg(["size","median"])
        for (year,value), metrics in grouped.iterrows():
            category_rows.append((name,year,value,int(metrics["size"]),metrics["median"]))
    write(pd.DataFrame(category_rows,columns=["feature","year","category","records","median_sale_price"]),
          path,"category_frequencies")
    quarterly = data.groupby(["sale_year","quarter"], observed=True).sale_price.agg(["size","median"])
    write(quarterly.reset_index(),path,"quarterly_market")
    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot([f"{y}Q{q}" for y,q in quarterly.index],quarterly["median"],marker=".")
    ax.tick_params(axis="x", rotation=60)
    ax.set(title="NYC development median sale price",ylabel="USD")
    save(fig,path,"quarterly_price")
    fig, ax = plt.subplots(figsize=(9,9))
    year_missing = missing.groupby(data.sale_year).mean().T
    sns.heatmap(year_missing, ax=ax, cmap="viridis", vmin=0, vmax=1)
    ax.set(title="Development missing fraction by year")
    save(fig,path,"missingness_heatmap")
    sample_map = data.dropna(subset=["latitude","longitude"])
    if not sample_map.empty:
        fig, ax = plt.subplots(figsize=(6,6))
        marks = ax.hexbin(sample_map.longitude, sample_map.latitude, C=np.log1p(sample_map.sale_price),
                          reduce_C_function=np.median, gridsize=45, mincnt=5)
        fig.colorbar(marks,ax=ax,label="Median log1p sale price")
        ax.set(xlabel="Longitude",ylabel="Latitude",title="Development spatial price · 2019–2022")
        save(fig,path,"spatial_price")
    property_vars = [x for x in ("lotarea","bldgarea","property_age","building_area_per_unit") if x in num]
    if property_vars:
        fig, axes = plt.subplots(len(property_vars),2,figsize=(9,2.5*len(property_vars)),squeeze=False)
        for row, name in zip(axes,property_vars):
            values = num[name].dropna()
            row[0].hist(values,bins=50)
            row[1].boxplot(values,vert=False)
            row[0].set_ylabel(name)
        save(fig,path,"numeric_distributions")
    repeated = data.groupby("bbl").sale_date.agg(["size","nunique"])
    write(repeated.groupby(["size","nunique"]).size().rename("parcels").reset_index(),path,"repeated_parcels")
    reasons = inventory.exclusion_reason.fillna("candidate").value_counts().rename_axis("reason").reset_index(name="records")
    write(reasons,path,"development_transaction_screen")
    scenarios = []
    for cutoff in (1,1000,5000,10000,25000,50000):
        subset = inventory.loc[inventory.property_type.notna() & inventory.bbl.notna()
                               & inventory.sale_date.notna() & inventory.sale_price.ge(cutoff)]
        by = subset.groupby(["sale_year","borough_name","property_type"], observed=True).sale_price
        for key, metrics in by.agg(["size","median","min","max"]).iterrows():
            scenarios.append((cutoff,*key,*metrics))
    write(pd.DataFrame(scenarios,columns=["minimum_price","year","borough","type","records","median","min","max"]),
          path,"price_threshold_sensitivity")
