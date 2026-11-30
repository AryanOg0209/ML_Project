"""Bounded parallel scheduler for the same fold-local Phase 07 trials."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from scipy.stats import boxcox
from threadpoolctl import threadpool_limits

from src.phase05_study import development, normalized
from src.phase06_baseline import primary_folds
from src.phase07_models import NAMES, THREADS, TRIALS, recipes
from src.phase07_tuning import CACHE, REPORTS, cache_fingerprint, dimension, project, run_trial, transform_design

WORKERS = 3
EXPENSIVE_FIRST = ("gbm","adaboost","forest","catboost","tree","xgboost","lightgbm","pca_ridge","ridge")


def study():
    root = CACHE/cache_fingerprint()/"tuning"
    root.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    X,y,_,cats,folds = development()
    X = normalized(X,cats)
    parameters = {model:recipes(model) for model in NAMES}
    results = []
    with threadpool_limits(limits=THREADS), ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for partition,fold,tr,va in primary_folds(folds):
            if partition != "oof":
                continue
            then = perf_counter()
            ids = root/f"fold_{fold}_ids.json"
            membership={"train":tr,"validation":va}
            if ids.exists() and json.loads(ids.read_text()) != membership:
                raise ValueError("Cached fold IDs do not match")
            if not ids.exists():
                ids.write_text(json.dumps(membership))
            _,a,b=transform_design(X,cats,tr,va)
            ytr,yva=y.loc[tr].to_numpy(),y.loc[va].to_numpy()
            yt,power=boxcox(ytr)
            p,pa,pb=project(a,b)
            print("Shared design",fold,a.shape,round(perf_counter()-then,2),flush=True)
            pending={}
            for model in EXPENSIVE_FIRST:
                for index,param in enumerate(parameters[model]):
                    if model=="pca_ridge":
                        n=dimension(p,param["variance"])
                        tx,vx=pa[:,:n],pb[:,:n]
                    else:
                        tx,vx=a,b
                    future=pool.submit(run_trial,root,model,fold,index,param,tx,vx,yt,ytr,yva,power)
                    pending[future]=(model,index)
            for future in as_completed(pending):
                model,index=pending[future]
                try:
                    row=future.result()
                except Exception as exc:
                    for delayed in pending:
                        delayed.cancel()
                    with (root/"failures.jsonl").open("a",encoding="utf8") as stream:
                        stream.write(json.dumps({"fold":fold,"model":model,"trial":index,"reason":str(exc)})+"\n")
                    raise
                results.append(row)
                print("fit",fold,model,index,round(row["rmsle"],6),round(row["fit_seconds"],2),flush=True)
    frame=pd.DataFrame(results).sort_values(["fold","model","trial"])
    if len(frame)!=len(NAMES)*TRIALS*5:
        raise ValueError("Incomplete search")
    frame["params"]=frame.params.map(lambda value:json.dumps(value,sort_keys=True))
    frame.to_csv("reports/search_trials.csv",index=False)


if __name__=="__main__":
    study()
