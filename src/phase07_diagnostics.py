"""Evaluate preregistered PCA, seed and development split sensitivities."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import boxcox
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.phase03_clean import digest
from src.phase05_supplement import interactions
from src.phase06_baseline import primary_folds
from src.phase06_uncertainty import paired_intervals
from src.phase07_benchmark import load_data, select_best, tuned_trials
from src.phase07_execution import WORKERS
from src.phase07_models import NAMES, SEEDS, estimator
from src.phase07_pipeline import native_frame
from src.phase07_tuning import CACHE, REPORTS, cache_fingerprint, dimension, prediction, project, run_trial, transform_design
from src.plotting import plt


def design(X,y,cats,tr,va):
    a,b=transform_design(X,cats,tr,va)[1:]
    ytr,yva=y.loc[tr].to_numpy(),y.loc[va].to_numpy()
    yt,power=boxcox(ytr)
    return a,b,yt,ytr,yva,power


def run_matrix(directory, scheme, variant, name, fold, params, arrays, seed=42):
    key = f"{scheme}_{variant}".replace(" ","_")
    row=run_trial(directory,name,fold,key,params,*arrays,seed=seed)
    print(scheme,variant,name,fold,round(row["rmsle"],5),round(row["fit_seconds"],2),flush=True)
    return {**row,"scheme":scheme,"variant":variant}


def pca_and_seed(directory,X,y,cats,folds,best,trial_scores):
    pca_records, seed_records, paths, scree = [], [], [], []
    stage=directory/"pca_seed"
    stage.mkdir(parents=True,exist_ok=True)
    for partition,fold,tr,va in primary_folds(folds):
        if partition != "oof":
            continue
        a,b,*original=design(X,y,cats,tr,va)
        start=perf_counter()
        p,pa,pb=project(a,b)
        pca_seconds=perf_counter()-start
        for idx,value in enumerate(p.explained_variance_ratio_,1):
            scree.append({"fold":fold,"component":idx,"variance_ratio":value})
        tasks=[]
        for name in ("ridge","tree","lightgbm"):
            for threshold in ("off",.90,.95,.99):
                n=a.shape[1] if threshold=="off" else dimension(p,threshold)
                facts={"threshold":threshold,"components":n,
                       "pca_fit_and_transform_seconds":0. if threshold=="off" else pca_seconds,
                       "projected_train_bytes":0 if threshold=="off" else pa[:,:n].nbytes}
                if threshold=="off":
                    selected=trial_scores[trial_scores.model.eq(name) & trial_scores.fold.eq(fold)
                                          & trial_scores.trial.eq(best[name]["trial"])]
                    row=selected.iloc[0].to_dict()
                    pca_records.append({**row,"scheme":"pca","variant":"off",**facts})
                else:
                    args=(stage,"pca",str(threshold),name,fold,best[name]["params"],(pa[:,:n],pb[:,:n],*original))
                    tasks.append((args,pca_records,facts))
        for name in NAMES:
            if name in {"ridge","pca_ridge"}:
                continue
            for seed in SEEDS[1:]:
                args=(stage,"seed",str(seed),name,fold,best[name]["params"],(a,b,*original),seed)
                tasks.append((args,seed_records,{}))
        a1,b1,*_=design(interactions(X),y,cats,tr,va)
        for name in ("ridge","lightgbm"):
            args=(stage,"interactions","with",name,fold,best[name]["params"],(a1,b1,*original))
            tasks.append((args,paths,{}))
        for loss in ("squared_error","huber","absolute_error"):
            params={**best["gbm"]["params"],"loss":loss}
            if loss == best["gbm"]["params"]["loss"]:
                continue
            tasks.append(((stage,"robust_loss",loss,"gbm",fold,params,(a,b,*original)),paths,{}))
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            queue=[(pool.submit(run_matrix,*args),out,facts) for args,out,facts in tasks]
            for future,out,facts in queue:
                out.append({**future.result(),**facts})
        params=best["catboost"]["params"]
        out=stage/f"native_{fold}.csv"
        if not out.exists():
            yt,ytr,yva,power=original
            model=estimator("catboost",params,native_fields=cats)
            then=perf_counter()
            model.fit(native_frame(X.loc[tr],cats),yt)
            seconds=perf_counter()-then
            values=prediction(model,native_frame(X.loc[va],cats),power,float(ytr.max()))
            row={"scheme":"encoding","variant":"native","model":"catboost","fold":fold,"fit_seconds":seconds,
                 **valuation_metrics(yva,values)}
            pd.DataFrame([row]).to_csv(out,index=False)
        paths.extend(pd.read_csv(out).to_dict("records"))
    pd.DataFrame(pca_records).to_csv("reports/pca_sweep.csv",index=False)
    pd.DataFrame(seed_records).to_csv(REPORTS/"seed_stability.csv",index=False)
    pd.DataFrame(paths).to_csv(REPORTS/"pipeline_sensitivities.csv",index=False)
    curves=pd.DataFrame(scree)
    curves.to_csv(REPORTS/"pca_scree.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for fold,piece in curves.groupby("fold"):
        axes[0].plot(piece.component,piece.variance_ratio,label=fold)
        axes[1].plot(piece.component,piece.variance_ratio.cumsum(),label=fold)
    axes[0].set(xlabel="Principal component",ylabel="Explained variance ratio",title="Scree")
    axes[1].set(xlabel="Components retained",ylabel="Cumulative explained variance",title="Training-only PCA")
    for ax in axes:
        ax.legend(title="Fold")
    fig.tight_layout()
    fig.savefig(REPORTS/"pca_scree.png",dpi=130)
    plt.close(fig)


def validation_diagnostics(directory,X,y,meta,cats,folds,best):
    stage=directory/"validation"
    stage.mkdir(parents=True,exist_ok=True)
    rows=[]
    control=[]
    for (scheme,fold),part in folds.groupby(["scheme","fold"]):
        if scheme=="expanding_primary":
            continue
        tr=part.loc[part.assignment.eq("train"),"transaction_id"].tolist()
        va=part.loc[part.assignment.eq("validation"),"transaction_id"].tolist()
        arrays=design(X,y,cats,tr,va)
        for name in ("ridge","lightgbm"):
            row=run_matrix(stage,scheme,"frozen",name,fold,best[name]["params"],arrays)
            rows.append(row)
            if scheme in {"calendar_primary","training_year_sensitivity"}:
                path=stage/f"{name}_{fold}_{scheme}_frozen_42.npz"
                with np.load(path) as archive:
                    values=archive["prediction"]
                label="with_2019" if scheme=="calendar_primary" else "without_2019"
                control.append(meta.loc[va,["sale_date","borough_name","property_type","price_segment"]]
                               .assign(partition=name, model=label, actual=y.loc[va], predicted=values).reset_index())
    pd.DataFrame(rows).to_csv(REPORTS/"alternative_validation.csv",index=False)
    annual=pd.concat(control,ignore_index=True)
    for name,part in annual.groupby("partition"):
        ids=[piece.transaction_id.tolist() for _,piece in part.groupby("model")]
        if len(ids)!=2 or ids[0]!=ids[1]:
            raise ValueError(f"2019 sensitivity uses different held-out rows for {name}")
    paired_intervals(annual).to_csv(REPORTS/"training_2019_paired.csv",index=False)
    scores=[]
    for key in ("borough_name","property_type","price_segment"):
        for (name,variant,value),part in annual.groupby(["partition","model",key],observed=True):
            scores.append({"architecture":name,"training_variant":variant,"dimension":key,"value":value,
                           **valuation_metrics(part.actual,part.predicted)})
    pd.DataFrame(scores).to_csv(REPORTS/"training_2019_groups.csv",index=False)


def run(study):
    _,trials=tuned_trials()
    best=select_best(trials)
    X,y,meta,cats,folds=load_data()
    directory=CACHE/cache_fingerprint()/("diagnostics_"+digest(Path(__file__))[:12])
    with threadpool_limits(limits=2):
        if study=="pca":
            pca_and_seed(directory,X,y,cats,folds,best,trials)
        else:
            validation_diagnostics(directory,X,y,meta,cats,folds,best)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("pca","validation"))
    run(parser.parse_args().study)
