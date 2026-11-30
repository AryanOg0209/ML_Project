"""Aggregate representation diagnostics for the frozen splits."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.phase03_clean import development_labels
from src.phase04_verify import verify
from src.plotting import plt


def representation(distributions):
    results = []
    for key, frame in distributions.groupby(["scheme","fold","dimension"],sort=True):
        shares = frame.pivot_table(index="segment",columns="assignment",values="rows",
                                   aggfunc="sum",fill_value=0,observed=True)
        share = shares / shares.sum(axis=0)
        results.append((*key,float((share.train-share.validation).abs().sum()/2),
                        int((shares.validation==0).sum()),int((shares.train==0).sum())))
    return pd.DataFrame(results,columns=["scheme","fold","dimension","total_variation",
                                         "segments_absent_from_validation","segments_absent_from_train"])


def run(split_dir, cleaned, reports):
    proof = verify(split_dir)
    reports.mkdir(parents=True,exist_ok=True)
    fold_counts = pd.read_csv(split_dir/"fold_counts.csv")
    fold_dist = pd.read_csv(split_dir/"fold_distributions.csv")
    fold_counts["train_share"] = fold_counts.train/(fold_counts.train+fold_counts.validation)
    fold_counts.to_csv(reports/"fold_counts.csv",index=False)
    representation(fold_dist).to_csv(reports/"fold_distribution_shift.csv",index=False)
    fold_dist.to_csv(reports/"fold_distributions.csv",index=False)
    for name in ("role_distributions.csv","primary_reconciliation.csv"):
        (reports/name).write_bytes((split_dir/name).read_bytes())

    audit = pd.read_parquet(cleaned/"development_cleaning_audit.parquet")
    if not audit.sale_year.between(2019,2022).all():
        raise PermissionError("Retention diagnostics use development only")
    source = development_labels().set_index("transaction_id")
    cohort = audit[audit.sale_year.eq(2019)].join(source[["sale_price"]],on="transaction_id",validate="one_to_one")
    if cohort.sale_price.isna().any():
        raise ValueError("2019 diagnostic IDs do not reconcile")
    cohort["retained"] = cohort.primary_reason.isna()
    cohort["quarter"] = pd.to_datetime(cohort.sale_date).dt.quarter
    prices = json.loads((split_dir/"summary.json").read_text())["training_price_quintile_boundaries_usd"]
    cohort["price_segment"] = pd.cut(cohort.sale_price,[-float("inf"),*prices,float("inf")],labels=["Q1","Q2","Q3","Q4","Q5"])
    tables = []
    for dimension in ("borough_name","property_type","release_id","quarter","price_segment"):
        group = cohort.groupby(dimension,observed=True,dropna=False)
        metrics = group.agg(historically_matched=("retained","size"),cleaned=("retained","sum"),
                            baseline_median_price_usd=("sale_price","median")).reset_index()
        metrics["retention"] = metrics.cleaned / metrics.historically_matched
        tables.append(metrics.rename(columns={dimension:"segment"}).assign(dimension=dimension))
    pd.concat(tables,ignore_index=True).to_csv(reports/"retention_2019_segments.csv",index=False)
    cohort.groupby(["release_id",cohort.primary_reason.fillna("retained")],
                   observed=True).size().rename("rows").reset_index().to_csv(reports/"retention_2019_reasons.csv",index=False)
    by_release = cohort.groupby("release_id").retained.agg(["size","sum"])
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    role = pd.read_csv(split_dir/"primary_reconciliation.csv")
    role["state"] = role.purge_reason.fillna("").map({"":"retained","property_in_later_protected_role":"purged"})
    totals = role.groupby(["role","state"]).rows.sum().unstack(fill_value=0).reindex(["train","validation","calibration","final"])
    totals.plot.bar(stacked=True,ax=axes[0],color={"retained":"#274a67","purged":"#d4a14e"})
    axes[0].set(title="Frozen roles after parcel purge",ylabel="Transactions",xlabel="")
    axes[0].tick_params(axis="x",rotation=20)
    (100*by_release["sum"]/by_release["size"]).plot.bar(ax=axes[1],color="#274a67")
    axes[1].set(title="2019 cleaning retention by snapshot",ylabel="Retained (%)",xlabel="PLUTO release",ylim=(0,100))
    axes[1].tick_params(axis="x",rotation=0)
    fig.tight_layout()
    fig.savefig(reports/"split_and_retention.png",dpi=130,bbox_inches="tight")
    plt.close(fig)
    (reports/"verification.json").write_text(json.dumps(proof,indent=2)+chr(10),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",type=Path,required=True)
    parser.add_argument("--cleaned",type=Path,required=True)
    parser.add_argument("--reports",type=Path,default=Path("reports/phase04"))
    args=parser.parse_args()
    run(args.split,args.cleaned,args.reports)
