"""Verify persisted Phase 04 manifests, deterministic reruns and safe fold access."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.phase03_clean import digest, policy_digest
from src.phase04_split import verify_primary


def content(path, name, hashes):
    expected = hashes.get(name)
    if not expected or digest(path / name) != expected:
        raise ValueError(f"Invalid split checksum: {name}")
    return pd.read_parquet(path / name)


def verify(path):
    summary = json.loads((path/"summary.json").read_text(encoding="utf-8"))
    if summary["protected_targets_opened"] or policy_digest(summary["config"]) != summary["config_sha256"]:
        raise ValueError("Invalid split configuration or protected access flag")
    hashes = summary["sha256"]
    meta = content(path,"manifest.parquet",hashes)
    folds = content(path,"folds.parquet",hashes)
    purges = content(path,"fold_purges.parquet",hashes)
    verify_primary(meta)
    active = meta[meta.purge_reason.eq("")]
    if len(meta) != summary["rows"] or not meta.dataset_hash.eq(summary["dataset_sha256"]).all():
        raise ValueError("Manifest dataset anchor mismatch")
    if not meta.config_hash.eq(summary["config_sha256"]).all() or not meta.version.eq(summary["config"]["version"]).all():
        raise ValueError("Rows do not match frozen split config")
    if meta.loc[meta.sale_year.ge(2023),"price_segment"].notna().any():
        raise ValueError("Protected role contains price-derived data")
    if not folds.assignment.isin(("train","validation")).all():
        raise ValueError("Unknown assignment")
    if folds.duplicated(["scheme","fold","transaction_id"]).any():
        raise ValueError("Fold contains duplicate transactions")
    joined = folds.merge(meta,on="transaction_id",how="left",validate="many_to_one")
    if joined.sale_year.isna().any() or joined.sale_year.ge(2023).any():
        raise PermissionError("Non-development IDs in persisted folds")
    ordinary = joined.scheme.ne("known_property_sensitivity")
    if joined.loc[ordinary,"purge_reason"].ne("").any():
        raise ValueError("Purged properties in primary or auxiliary unseen workflows")
    if purges.duplicated(["scheme","fold","transaction_id"]).any():
        raise ValueError("Duplicate fold purge records")
    if not purges.merge(folds,on=["scheme","fold","transaction_id"]).empty:
        raise ValueError("Fold purges are also active")
    regimes = {
        "expanding_primary": "property_hash", "calendar_primary": "property_hash",
        "training_year_sensitivity":"property_hash","chronological_ratio":"property_hash",
        "fixed_2022_training_budget":"property_hash","spatial_block_groupkfold":"block_hash",
        "leave_borough_out":"borough_name","future_unseen_borough":"borough_name",
    }
    temporal = {"expanding_primary","expanding_repeat_allowed","calendar_primary",
                "known_property_sensitivity","training_year_sensitivity","chronological_ratio",
                "fixed_2022_training_budget","future_unseen_borough"}
    for (scheme,name),part in joined.groupby(["scheme","fold"],sort=False):
        train = part[part.assignment.eq("train")]
        val = part[part.assignment.eq("validation")]
        if train.empty or len(val)<summary["config"]["minimum_fold_validation_rows"]:
            raise ValueError(f"Insufficient persisted fold coverage: {scheme}/{name}")
        if scheme in temporal and train.sale_date.max()+pd.Timedelta(days=summary["config"]["embargo_days"])>=val.sale_date.min():
            raise ValueError(f"Persisted fold violates chronology: {scheme}/{name}")
        groups = regimes.get(scheme)
        if groups and set(train[groups]) & set(val[groups]):
            raise ValueError(f"Persisted fold violates group split: {scheme}/{name}")
        if scheme=="known_property_sensitivity" and not set(val.property_hash).issubset(train.property_hash):
            raise ValueError("Repeat-sale evaluation includes properties without earlier training sales")
        if scheme=="random_price_stratified" and (
            val.price_segment.value_counts().min()<summary["config"]["minimum_price_segment_rows"]
        ):
            raise ValueError("Missing price stratum")
    if joined[joined.scheme.eq("expanding_primary")].fold.nunique()!=5:
        raise ValueError("Expected five primary tuning folds")
    counts={role:len(part) for role,part in active.groupby("role")}
    if any(row["retained"]!=counts.get(role,0) for role,row in summary["roles"].items()):
        raise ValueError("Persisted roles disagree with summary")
    return {"sha256":hashes,"dataset_sha256":summary["dataset_sha256"],
            "config_sha256":summary["config_sha256"],"primary_role_counts":counts,
            "folds":len(folds[["scheme","fold"]].drop_duplicates()),
            "protected_targets_opened":False}


def development_fold(path, scheme, name):
    """Return checksum-bound development IDs for a single named fold."""
    audited = verify(path)
    rows = content(path,"folds.parquet",audited["sha256"])
    selected = rows[rows.scheme.eq(scheme) & rows.fold.eq(str(name))]
    if selected.empty:
        raise ValueError("Unknown development fold")
    return selected.copy()


def run(path, repeat=None):
    result = verify(path)
    if repeat:
        if result != verify(repeat):
            raise ValueError("Independent split manifests differ")
        result["deterministic_manifests"] = True
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--repeat",type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.run,args.repeat),indent=2))
