"""Compile the Phase 05 gate evidence from completed fold trials."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase03_clean import digest
from src.phase05_study import CACHE, REPORTS, SPLITS, development, preprocessor, normalized
from src.phase05_study import __file__ as study_source
from scipy.stats import spearmanr
from src.plotting import plt


def pooled(frame):
    measures = ["imputer","encoder","indicators","categorical_missing","model","target"]
    groups = []
    for path, part in frame.groupby(measures, sort=True):
        weight = part.rows / part.rows.sum()
        groups.append(dict(zip(measures,path)) | {
            "folds":len(part),
            "rows":int(part.rows.sum()),
            "rmsle":np.sqrt((part.rmsle**2*weight).sum()),
            "rmse":np.sqrt((part.rmse**2*weight).sum()),
            "mae":(part.mae*weight).sum(),
            "bias":(part.bias*weight).sum(),
            "seconds":part.seconds.sum(),
            "zero_predictions":part.zero_predictions.sum(),
        })
    return pd.DataFrame(groups).sort_values("rmsle")


def run():
    pre = pd.read_csv(REPORTS/"imputation_comparison.csv")
    target = pd.read_csv(REPORTS/"target_comparison.csv")
    masks = pd.read_csv(REPORTS/"masking_reconstruction.csv")
    if len(pre)!=70 or len(target)!=30 or set(masks.rate)!={.05,.10,.20} or set(masks.pattern)!={"uniform","cohort_weighted"}:
        raise ValueError("Incomplete Phase 05 trial families")
    fold_rows = pre.groupby("fold").rows.nunique()
    if not fold_rows.eq(1).all() or not pre.groupby(["model","fold"]).size().ge(4).all():
        raise ValueError("Phase 05 fold rows disagree")
    first, last = pooled(pre), pooled(target)
    first.to_csv(REPORTS/"preprocessing_pooled.csv",index=False)
    last.to_csv(REPORTS/"target_pooled.csv",index=False)
    X,y,_,cats,folds = development()
    X = normalized(X,cats)
    splits = folds[folds.scheme.eq("expanding_primary")]
    ncols = [c for c in X if c not in cats]
    details = []
    for name, fold in splits.groupby("fold",sort=True):
        ids = fold.loc[fold.assignment.eq("train"),"transaction_id"]
        train = X.loc[ids,ncols]
        # The training-only median is used solely for a numerical-design diagnostic.
        train = train.fillna(train.median())
        train = train.loc[:,train.std().gt(0)]
        matrix = train.corr()
        if name == 5 or str(name) == "5":
            matrix.to_csv(REPORTS/"training_numeric_correlation_fold5.csv")
        corr = matrix.to_numpy()
        rank = np.linalg.matrix_rank(corr)
        variance = np.diag(np.linalg.inv(corr)) if rank==len(train.columns) else np.repeat(np.nan,len(train.columns))
        for feature,value in zip(train.columns,variance):
            details.append((name,feature,len(ids),rank,len(train.columns),np.linalg.cond(corr),value))
    pd.DataFrame(details,columns=["fold","feature","training_rows","rank","dimensions","correlation_condition","vif"]).to_csv(
        REPORTS/"fold_collinearity.csv",index=False)
    best = last.iloc[0]
    recipe = (best.imputer,best.encoder,bool(best.indicators),best.categorical_missing,best.model,best.target)
    from hashlib import sha256
    key = sha256(json.dumps([digest(SPLITS/"folds.parquet"),digest(Path(study_source)),"5",recipe],sort_keys=True).encode()).hexdigest()
    values = pd.read_parquet(CACHE/f"{key}.parquet").set_index("transaction_id").prediction
    actual = y.loc[values.index].to_numpy()
    pred = values.to_numpy()
    diagnostic = {}
    for label, residual in [("dollar", pred-actual), ("log1p", np.log1p(pred)-np.log1p(actual))]:
        test = spearmanr(pred, np.abs(residual))
        diagnostic[label] = {"rank_correlation": float(test.statistic), "nominal_p_value": float(test.pvalue)}
    diagnostic["assumption"] = "Nominal Spearman tests treat observations as independent. Property, time and geography dependence can invalidate these p-values. Rank correlations remain descriptive."
    (REPORTS/"residual_diagnostic.json").write_text(json.dumps(diagnostic, indent=2), encoding="utf8")
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].hexbin(pred, pred-actual, gridsize=42,bins="log",mincnt=2)
    axes[0].set(xlabel="Fitted sale price (USD)",ylabel="Signed residual (USD)",title="Original scale")
    axes[1].hexbin(np.log1p(pred),np.log1p(pred)-np.log1p(actual),gridsize=42,bins="log",mincnt=2)
    axes[1].set(xlabel="Fitted log1p price",ylabel="Signed log1p residual",title="Log scale")
    fig.suptitle(f"Phase 05 expanding fold 5 • {best.model} / {best.target}")
    fig.tight_layout()
    fig.savefig(REPORTS/"target_residuals.png",dpi=135,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    run()
