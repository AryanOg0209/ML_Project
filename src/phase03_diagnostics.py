"""Supplemental development-only missingness and duplicate diagnostics."""
import argparse
import json
from math import log1p
from pathlib import Path

import duckdb
import pandas as pd
from pyarrow.parquet import read_schema

from src.nyc_access import sales_paths
from src.phase02b import NYC
from src.phase03_clean import development_labels
from src.phase02b_feature_matrix import definitions


def run(replay, output):
    output.mkdir(parents=True, exist_ok=True)
    columns = [name for name, *_ in definitions()]
    provenance = ["transaction_id", "sale_year", "sale_date", "borough_name",
                  "property_type", "release_id", "acs_vintage"]
    expected = [*provenance, *columns]
    if "sale_price" in read_schema(replay).names:
        raise ValueError("Expected price-free replay")
    data = pd.read_parquet(replay, columns=expected)
    if not data.sale_year.between(2019, 2022).all():
        raise PermissionError("Diagnostics are development-only")
    labels = development_labels()
    data = data.merge(labels[["transaction_id","sale_price"]], validate="one_to_one", on="transaction_id")
    if data.sale_price.isna().any():
        raise ValueError("Candidate observations and development prices disagree")
    data["quarter"] = pd.to_datetime(data.sale_date).dt.quarter
    data["property_age"] = data.sale_year - data.yearbuilt
    data["price_segment"] = pd.cut(data.sale_price, [0,250000,500000,1000000,2000000,float("inf")])
    data["age_segment"] = pd.cut(data.property_age, [-1,10,30,60,100,float("inf")])
    missing = data[columns].isna()
    pd.DataFrame({"feature":columns,"missing":missing.sum().to_numpy(),"fraction":missing.mean().to_numpy(),
                  "distinct":data[columns].nunique().to_numpy()}).to_csv(output/"all_candidate_missingness.csv",index=False)
    for key in ("sale_year","quarter","borough_name","property_type","release_id","acs_vintage","price_segment","age_segment"):
        missing.groupby(data[key], observed=True, dropna=False).mean().T.to_csv(output/f"candidate_missingness_{key}.csv")
    numeric = data[columns].select_dtypes(include="number")
    price = data.sale_price
    association = pd.DataFrame({
        "paired_observations":numeric.notna().sum(),
        "pearson_price":numeric.corrwith(price),
        "spearman_price":numeric.corrwith(price,method="spearman"),
        "pearson_log1p_price":numeric.corrwith(price.map(log1p)),
    })
    association.to_csv(output/"development_price_associations.csv",index_label="feature")
    from src.plotting import plt

    points = data.dropna(subset=["latitude","longitude","bldgarea"])
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    counts = axes[0].hexbin(points.longitude,points.latitude,gridsize=48,bins="log",mincnt=4)
    fig.colorbar(counts,ax=axes[0],label="Sales per cell, log scale")
    axes[0].set(xlabel="Longitude",ylabel="Latitude",title="NYC geographic sales density")
    price_surface = axes[1].hexbin(points.bldgarea, points.sale_price, xscale="log",yscale="log",
                                  gridsize=40,bins="log",mincnt=3)
    fig.colorbar(price_surface,ax=axes[1],label="Sales per cell, log scale")
    axes[1].set(xlabel="Gross building area (ft²)",ylabel="Sale price (USD)",title="Building area and sale price")
    fig.suptitle("Historically matched development transactions, 2019–2022")
    fig.tight_layout()
    fig.savefig(output/"development_density_and_area_price.png",dpi=130,bbox_inches="tight")
    plt.close(fig)
    with duckdb.connect(config={"memory_limit":"256MB","threads":2}) as con:
        files = sales_paths(NYC/"sales","train") + sales_paths(NYC/"sales","validation")
        sales = con.read_parquet(files).filter("sale_year BETWEEN 2019 AND 2022")
        sales.create_view("all_sales")
        exact = con.sql("""
            SELECT sale_year, sum(copies-1) AS duplicate_copies
            FROM (SELECT *, count(*) AS copies FROM all_sales GROUP BY ALL)
            GROUP BY 1 ORDER BY 1
        """).df()
    exact.to_csv(output/"exact_standardized_source_duplicates.csv",index=False)
    earlier = labels[labels.exclusion_reason.eq("possible_duplicate")]
    conflicting = labels[labels.exclusion_reason.isna()].groupby(["bbl","sale_date"]).size()
    with (output/"duplicate_diagnostics.json").open("w",encoding="utf-8") as stream:
        json.dump({"development_frozen_possible_duplicate_exclusions":len(earlier),
                   "retained_same_parcel_and_date_groups":int(conflicting.gt(1).sum()),
                   "interpretation":"Multiple same-date rows can be distinct deeds or representations; no additional cap."},
                  stream,indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    run(args.replay,args.output)
