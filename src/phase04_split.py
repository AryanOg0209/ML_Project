"""Freeze NYC splits from the verified Phase 03 dataset without held-out targets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp

import duckdb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, train_test_split

from src.nyc_access import restricted_features
from src.phase02b import NYC
from src.phase03_clean import FORBIDDEN, ROLE, development_labels, digest, policy_digest
from src.phase03_verify import verify

ROLES = ("train", "validation", "calibration", "final")
DIMENSIONS = ("sale_year", "borough_name", "property_type", "price_segment")
META = ["transaction_id", "bbl", "sale_date", "sale_year", "borough_name", "property_type"]
COLUMNS = ["transaction_id", "sale_date", "sale_year", "borough_name", "property_type",
           "property_hash", "block_hash", "role", "purge_reason"]


def stable_hash(value):
    return sha256(value.encode("ascii")).hexdigest()


def load_population(cleaned):
    evidence = verify(cleaned)
    anchor = json.loads(Path("reports/phase03/verification.json").read_text(encoding="utf-8"))
    for field in ("sha256", "records_by_year", "policy_sha256"):
        if json.dumps(evidence[field],sort_keys=True) != json.dumps(anchor[field],sort_keys=True):
            raise ValueError(f"Phase 03 checkpoint mismatch: {field}")
    dev = development_labels()
    protected = []
    with duckdb.connect(config={"memory_limit":"256MB","threads":2}) as con:
        for role in ("calibration","final"):
            protected.append(restricted_features(con, NYC / "restricted", role)
                             .project(", ".join(META)).df())
    population = pd.concat([dev[[*META, "sale_price"]], *protected], ignore_index=True)
    if not population.transaction_id.is_unique:
        raise ValueError("Source transaction identities overlap")
    indexed = population.set_index("transaction_id")
    parts = []
    for year, role in ROLE.items():
        ids = pd.read_parquet(cleaned / role / f"{year}_features.parquet",columns=["transaction_id"])
        part = ids.join(indexed, on="transaction_id", validate="one_to_one")
        if not part.sale_year.eq(year).all() or (year <= 2022 and part.sale_price.isna().any()):
            raise ValueError(f"Cleaned partition cannot be reconciled for {year}")
        parts.append(part)
    out = pd.concat(parts,ignore_index=True).sort_values("transaction_id").reset_index(drop=True)
    out["sale_date"] = pd.to_datetime(out.sale_date).dt.normalize()
    if (out.sale_date.isna().any() or not out.sale_date.dt.year.eq(out.sale_year).all()
        or not out.bbl.str.fullmatch(r"[1-5][0-9]{9}",na=False).all()):
        raise ValueError("Invalid dates or parcel keys")
    out["property_hash"] = out.bbl.map(stable_hash)
    out["block_hash"] = out.bbl.str[:6].map(stable_hash)
    out["role"] = out.sale_year.map(ROLE)
    return out.drop(columns="bbl"), evidence


def strict_roles(data):
    result = data.copy()
    result["purge_reason"] = ""
    later_groups = set()
    for role in reversed(ROLES):
        at_role = result.role.eq(role)
        overlap = at_role & result.property_hash.isin(later_groups)
        result.loc[overlap,"purge_reason"] = "property_in_later_protected_role"
        later_groups.update(result.loc[at_role,"property_hash"])
    return result


def verify_primary(data):
    if not data.transaction_id.is_unique or not data.sale_year.map(ROLE).eq(data.role).all():
        raise ValueError("Role assignment or transaction identity failed")
    if not data.sale_date.dt.year.eq(data.sale_year).all():
        raise ValueError("Role calendar metadata disagrees with transaction date")
    expected = strict_roles(data).purge_reason
    if not expected.equals(data.purge_reason):
        raise ValueError("Unexpected or omitted primary purge")
    used = data[data.purge_reason.eq("")]
    if used.groupby("property_hash").role.nunique().gt(1).any():
        raise ValueError("Primary property groups overlap")
    if any(used.loc[used.role.eq(left),"sale_date"].max() >= used.loc[used.role.eq(right),"sale_date"].min()
           for left,right in zip(ROLES, ROLES[1:])):
        raise ValueError("Primary dates overlap")


def fold(scheme, name, train, validation, embargo_days=0, temporal=False, groups=None):
    if train.empty or validation.empty:
        raise ValueError(f"Empty train or evaluation for {name}")
    if not train.index.is_unique or not validation.index.is_unique or not train.index.intersection(validation.index).empty:
        raise ValueError(f"Overlapping fold transactions: {name}")
    if not train.sale_year.le(2022).all() or not validation.sale_year.le(2022).all():
        raise PermissionError("Calibration/final records cannot enter development folds")
    if temporal and train.sale_date.max() + pd.Timedelta(days=embargo_days) >= validation.sale_date.min():
        raise ValueError(f"Temporal fold or embargo violated: {name}")
    if groups and set(train[groups]) & set(validation[groups]):
        raise ValueError(f"Group isolation violated: {name}")
    pieces = []
    for assignment, frame in (("train",train),("validation",validation)):
        pieces.append(pd.DataFrame({"scheme":scheme,"fold":name,"assignment":assignment,
                                    "transaction_id":frame.index}))
    return pd.concat(pieces,ignore_index=True)


def before(data, date, days):
    return data[data.sale_date < date - pd.Timedelta(days=days)]


def without_properties(train, evaluation):
    return train[~train.property_hash.isin(evaluation.property_hash)]


def generate_folds(data, config):
    kept = data[data.purge_reason.eq("")].set_index("transaction_id")
    tuning = kept[kept.role.eq("train")]
    validation = kept[kept.role.eq("validation")]
    days = config["embargo_days"]
    folds = []
    purges = []

    def add(scheme, name, train, evaluation, temporal=False, group=None, purge=False):
        if purge:
            filtered = without_properties(train, evaluation)
            lost = train.loc[~train.index.isin(filtered.index)]
            purges.extend((scheme,name,identity,"property_in_fold_evaluation") for identity in lost.index)
            train = filtered
            group = group or "property_hash"
        if len(evaluation) < config["minimum_fold_validation_rows"]:
            raise ValueError(f"Evaluation sample too small for {name}")
        folds.append(fold(scheme,name,train,evaluation,days,temporal,group))

    boundaries = pd.to_datetime(config["expanding_boundaries"])
    if len(boundaries) != 6 or not boundaries.is_monotonic_increasing or not boundaries.is_unique:
        raise ValueError("Expected five ordered evaluation windows")
    for i, (start, end) in enumerate(zip(boundaries,boundaries[1:]), 1):
        evaluation = tuning[tuning.sale_date.ge(start) & tuning.sale_date.lt(end)]
        earlier = before(tuning, start, days)
        add("expanding_primary",str(i),earlier,evaluation,True,purge=True)
        add("expanding_repeat_allowed",str(i),earlier,evaluation,True)
    training = before(tuning,validation.sale_date.min(),days)
    add("calendar_primary","frozen_2022",training,validation,True,purge=True)
    add("training_year_sensitivity","exclude_2019",training[training.sale_year.ne(2019)],validation,True,purge=True)
    permissive = data.set_index("transaction_id")
    permissive = permissive[permissive.role.eq("train") & permissive.property_hash.isin(validation.property_hash)]
    known_evaluation = validation[validation.property_hash.isin(permissive.property_hash)]
    if not known_evaluation.empty:
        all_earlier = data[data.role.eq("train") & data.purge_reason.ne("")].set_index("transaction_id")
        all_earlier = all_earlier[all_earlier.property_hash.isin(known_evaluation.property_hash)]
        earlier = before(pd.concat([training,all_earlier]),known_evaluation.sale_date.min(),days)
        add("known_property_sensitivity","2022_repeat_parcels",earlier,known_evaluation,True)
    for ratio in config["train_ratios"]:
        label = str(round(100*ratio))
        for stratify,scheme in ((None,"random"),(tuning.price_segment,"random_price_stratified")):
            tr,te = train_test_split(tuning,train_size=ratio,random_state=config["seed"],stratify=stratify)
            if stratify is not None and te.price_segment.value_counts().min() < config["minimum_price_segment_rows"]:
                raise ValueError("Insufficient stratified price segment coverage")
            add(scheme,label,tr,te)
        sorted_dates = tuning.sale_date.sort_values().reset_index(drop=True)
        cutoff = sorted_dates.iloc[min(int(len(sorted_dates)*ratio),len(sorted_dates)-1)]
        add("chronological_ratio",label,before(tuning,cutoff,days),tuning[tuning.sale_date.ge(cutoff)],True,purge=True)
        # Keep 2022 identical across budgets. Truncate only the earlier training pool.
        start = sorted_dates.iloc[int(len(sorted_dates)*(1-ratio))]
        add("fixed_2022_training_budget",label,training[training.sale_date.ge(start)],validation,True,purge=True)
    for i,(tr,te) in enumerate(GroupKFold(n_splits=5).split(tuning,groups=tuning.block_hash),1):
        add("spatial_block_groupkfold",str(i),tuning.iloc[tr],tuning.iloc[te],group="block_hash")
    for borough in sorted(tuning.borough_name.unique()):
        evaluation = tuning[tuning.borough_name.eq(borough)]
        add("leave_borough_out",borough,tuning[~tuning.borough_name.eq(borough)],evaluation,group="borough_name")
        future = validation[validation.borough_name.eq(borough)]
        earlier = before(tuning[~tuning.borough_name.eq(borough)],future.sale_date.min(),days)
        add("future_unseen_borough",borough,earlier,future,True,"borough_name",purge=True)
    return (pd.concat(folds,ignore_index=True).sort_values(["scheme","fold","assignment","transaction_id"]),
            pd.DataFrame(purges,columns=["scheme","fold","transaction_id","purge_reason"]))


def fit_fold_transformer(transformer, X, y, assignments):
    """Clone and fit preprocessing using only the IDs assigned to fold training."""
    if set(assignments.assignment.unique()) != {"train","validation"} or not assignments.transaction_id.is_unique:
        raise ValueError("Expected unambiguous fold assignments")
    if not X.index.is_unique or not y.index.is_unique:
        raise ValueError("Ambiguous feature or target identity")
    ids = assignments.loc[assignments.assignment.eq("train"),"transaction_id"]
    excluded = FORBIDDEN | set(COLUMNS) | {
        "scheme", "fold", "assignment", "price_segment", "config_hash", "dataset_hash", "version"
    }
    if set(X.columns) & excluded:
        raise ValueError("Features include a forbidden column")
    return clone(transformer).fit(X.loc[ids], y.loc[ids])


def historical_reference(reference, cutoff, transaction_id, allowed_ids, protected_groups=()):
    """Default fixed-store reference guard. Unknown target publication dates are ineligible."""
    return reference[
        reference.transaction_id.isin(allowed_ids) & reference.sale_date.lt(cutoff) & reference.available_at.notna()
        & reference.available_at.lt(cutoff) & reference.transaction_id.ne(transaction_id)
        & ~reference.property_hash.isin(protected_groups)
    ]


def write_diagnostics(data, folds, path):
    active = data[data.purge_reason.eq("")]
    pd.concat([active.groupby(["role",key],observed=True,dropna=False).size().rename("rows")
               .reset_index().rename(columns={key:"segment"}).assign(dimension=key)
               for key in DIMENSIONS],ignore_index=True).to_csv(path/"role_distributions.csv",index=False)
    joined = folds.merge(data.drop(columns=["sale_price"]),on="transaction_id",how="left",validate="many_to_one")
    if joined.sale_year.isna().any() or len(joined) != len(folds):
        raise ValueError("Fold diagnostics did not reconcile with manifest assignments")
    counts = []
    for (scheme,name), part in joined.groupby(["scheme","fold"],sort=True):
        tr = part[part.assignment.eq("train")]
        va = part[part.assignment.eq("validation")]
        counts.append(dict(scheme=scheme,fold=name,train=len(tr),validation=len(va),
                           train_last_date=tr.sale_date.max(),validation_first_date=va.sale_date.min(),
                           validation_last_date=va.sale_date.max(),
                           shared_properties=len(set(tr.property_hash)&set(va.property_hash)),
                           shared_boroughs=len(set(tr.borough_name)&set(va.borough_name))))
    pd.DataFrame(counts).to_csv(path/"fold_counts.csv",index=False)
    grouping = ["scheme","fold","assignment"]
    distributions = [joined.groupby([*grouping,key],observed=True,dropna=False).size().rename("rows")
                     .reset_index().rename(columns={key:"segment"}).assign(dimension=key) for key in DIMENSIONS]
    pd.concat(distributions,ignore_index=True).to_csv(path/"fold_distributions.csv",index=False)


def run(cleaned, output, config_path):
    if output.exists():
        raise FileExistsError("Split output already exists; choose a new versioned path")
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    cfg_hash = policy_digest(cfg)
    data, proof = load_population(cleaned)
    dataset_hash = policy_digest(proof["sha256"])
    data = strict_roles(data)
    verify_primary(data)
    prices = data.loc[data.role.eq("train") & data.purge_reason.eq(""),"sale_price"]
    bounds = list(prices.quantile([.2,.4,.6,.8]))
    data["price_segment"] = pd.cut(data.sale_price,[-np.inf,*bounds,np.inf],labels=["Q1","Q2","Q3","Q4","Q5"])
    folds,purges = generate_folds(data,cfg)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(mkdtemp(prefix=output.name+".partial.",dir=output.parent))
    private = data[COLUMNS].assign(dataset_hash=dataset_hash,config_hash=cfg_hash,
                                   version=cfg["version"],price_segment=data.price_segment)
    private.to_parquet(stage/"manifest.parquet",index=False)
    folds.to_parquet(stage/"folds.parquet",index=False)
    purges.to_parquet(stage/"fold_purges.parquet",index=False)
    write_diagnostics(data,folds,stage)
    data.groupby(["role","purge_reason","sale_year","borough_name","property_type"],observed=True).size().rename(
        "rows").reset_index().to_csv(stage/"primary_reconciliation.csv",index=False)
    primary = data.groupby("role").purge_reason.agg(input_rows="size",retained=lambda series:series.eq("").sum())
    summary = {"dataset_sha256":dataset_hash,"config_sha256":cfg_hash,"config":cfg,"rows":len(data),
               "roles":primary.to_dict(orient="index"),"training_price_quintile_boundaries_usd":bounds,
               "protected_targets_opened":False}
    summary["sha256"] = {name:digest(stage/name) for name in ("manifest.parquet","folds.parquet","fold_purges.parquet")}
    (stage/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    stage.rename(output)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=Path("configs/phase04_splits.json"))
    args=parser.parse_args()
    run(args.cleaned,args.output,args.config)
