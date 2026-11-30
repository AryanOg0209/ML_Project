"""Phase 05 experimental zoning encoding from recorded and dated training sales."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.phase03_clean import digest
from src.phase05_study import REPORTS, development, normalized, original_metrics, preprocessor

EVIDENCE = Path("data/processed/nyc/acris/reference.parquet")


def historical_stats(cutoffs, reference):
    ordered = reference.sort_values("available_at",kind="stable")
    count = np.searchsorted(ordered.available_at.to_numpy(dtype="datetime64[ns]"),
                            cutoffs.to_numpy(dtype="datetime64[ns]"), side="left")
    totals = np.r_[0., ordered.log_price.cumsum().to_numpy()]
    return totals[count],count


def encode(query, reference):
    """Separate sale-day cutoff from the later conservative public-record bound."""
    if (reference.available_at.isna().any() or
        not reference.available_at.gt(reference.sale_date).all()):
        raise ValueError("Reference availability must be later than sale")
    total, counts = historical_stats(query.sale_date,reference)
    priors = np.divide(total,counts,out=np.zeros(len(query)),where=counts>0)
    delta = pd.Series(0.,index=query.index)
    counts_local = pd.Series(0,index=query.index)
    for zone, block in query.groupby("zone",dropna=False):
        if pd.isna(zone):
            continue
        local = reference[reference.zone.eq(zone)]
        zone_total,n = historical_stats(block.sale_date,local)
        positions = query.index.get_indexer(block.index)
        prior = priors[positions]
        delta.loc[block.index] = np.where(n>0,(zone_total-n*prior)/(n+20),0.)
        counts_local.loc[block.index] = n
    return delta,counts_local


def run():
    proof = json.loads((REPORTS/"acris_evidence.json").read_text(encoding="utf-8"))
    if proof["protected_targets_opened"] or digest(EVIDENCE)!=proof["sha256"]:
        raise ValueError("Invalid ACRIS provenance artifact")
    evidence = pd.read_parquet(EVIDENCE).set_index("transaction_id",verify_integrity=True)
    X,y,meta,cat,folds = development()
    X = normalized(X,cat)
    data = meta[["sale_date"]].assign(zone=X.zonedist1)
    measures = []
    folds = folds[folds.scheme.eq("expanding_primary")]
    for name, fold in folds.groupby("fold"):
        tr=fold.loc[fold.assignment.eq("train"),"transaction_id"]
        va=fold.loc[fold.assignment.eq("validation"),"transaction_id"]
        ids = evidence.index.intersection(tr)
        reference = data.loc[ids].join(evidence[["available_at"]]).assign(log_price=np.log1p(y.loc[ids]))
        tr_encoder,tr_support = encode(data.loc[tr],reference)
        va_encoder,va_support = encode(data.loc[va],reference)
        result = {"fold":name,"eligible_reference_transactions":len(ids),
                  "train_encoded_rows":int(tr_support.gt(0).sum()),
                  "validation_encoded_rows":int(va_support.gt(0).sum()),
                  "reference_min_support":1,"shrinkage_count":20}
        for recipe in ("onehot","historical_zoning"):
            start=perf_counter()
            a,b = X.loc[tr].copy(),X.loc[va].copy()
            categories = cat
            if recipe=="historical_zoning":
                a=a.drop(columns="zonedist1").assign(zone_prior_log_delta=tr_encoder)
                b=b.drop(columns="zonedist1").assign(zone_prior_log_delta=va_encoder)
                categories=[c for c in cat if c!="zonedist1"]
            preparer=preprocessor(a,categories,"median","onehot")
            train=preparer.fit_transform(a)
            validation=preparer.transform(b)
            pred=Ridge(alpha=10,solver="lsqr").fit(train,np.log1p(y.loc[tr])).predict(validation)
            measures.append({**result,"encoding":recipe,"seconds":perf_counter()-start,
                             **original_metrics(y.loc[va],np.expm1(np.maximum(pred,0)))})
        print(result,flush=True)
    pd.DataFrame(measures).to_csv(REPORTS/"historical_target_encoding.csv",index=False)


if __name__=="__main__":
    run()
