"""Run nine-model temporal tuning with cached training designs and trial artifacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import inv_boxcox
from scipy.stats import boxcox
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase05_study import SPLITS, development, normalized, preprocessor
from src.phase06_baseline import primary_folds
from src.phase07_models import NAMES, TRIALS, estimator, recipes

CACHE = Path("data/processed/nyc/phase07")
REPORTS = Path("reports/phase07")


def prediction(model, matrix, power, cap):
    raw = np.asarray(model.predict(matrix),dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite transformed forecast")
    # Monotonic inversion lets us enforce original-scale train support in transformed space.
    low = float(boxcox(np.array([1e-6]),lmbda=power)[0])
    high = float(boxcox(np.array([cap]),lmbda=power)[0])
    return inv_boxcox(np.clip(raw,low,high),power)


def f32(matrix):
    return matrix.astype(np.float32,copy=False)


def dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else matrix


def transform_design(X, cats, tr, va):
    prep = preprocessor(X.loc[tr],cats,"median","onehot")
    return prep,f32(prep.fit_transform(X.loc[tr])),f32(prep.transform(X.loc[va]))


def project(train, val):
    pca = PCA(svd_solver="full").fit(dense(train))
    return pca, f32(pca.transform(dense(train))), f32(pca.transform(dense(val)))


def dimension(pca, variance):
    return int(np.searchsorted(pca.explained_variance_ratio_.cumsum(),variance))+1


def cache_fingerprint():
    tracked = [SPLITS/"folds.parquet",SPLITS/"manifest.parquet",Path("src/phase07_models.py"),
               Path(__file__),Path("src/phase05_study.py"),Path("configs/phase05_preprocessing.json")]
    return sha256(json.dumps({str(f):digest(f) for f in tracked},sort_keys=True).encode()).hexdigest()[:16]


def run_trial(directory, name, fold, trial, params, train, val, yt, original_train, original_val, power, seed=42):
    path = directory/f"{name}_{fold}_{trial}_{seed}.npz"
    report = path.with_suffix(".json")
    if path.exists() and report.exists():
        row = json.loads(report.read_text())
        if digest(path) != row["sha256"]:
            raise ValueError(f"Invalid cached trial {path.name}")
        return row
    started = perf_counter()
    model = estimator(name,params,seed)
    model.fit(train,yt)
    seconds = perf_counter()-started
    start = perf_counter()
    predicted = prediction(model,val,power,float(original_train.max()))
    scoring = perf_counter()-start
    train_pred = prediction(model,train,power,float(original_train.max()))
    train_rmsle = np.sqrt(np.mean((np.log1p(train_pred)-np.log1p(original_train))**2))
    result = {"model":name,"fold":str(fold),"trial":trial,"seed":seed,"params":params,
              "train_rmsle":float(train_rmsle),"fit_seconds":seconds,"inference_seconds":scoring,
              "features":train.shape[1],"training_rows":len(original_train),
              "process_peak_bytes":peak_working_set_bytes(),
              **{k:float(v) for k,v in valuation_metrics(original_val,predicted).items()}}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,prediction=predicted)
    tmp.replace(path)
    result["sha256"] = digest(path)
    temp_report = report.with_suffix(".tmp")
    temp_report.write_text(json.dumps(result,allow_nan=False))
    temp_report.replace(report)
    return result


def study(stage):
    REPORTS.mkdir(parents=True,exist_ok=True)
    directory = CACHE/cache_fingerprint()/stage
    directory.mkdir(parents=True,exist_ok=True)
    X,y,_,cats,folds = development()
    X = normalized(X,cats)
    results = []
    with threadpool_limits(limits=2):
        for partition,fold,tr,va in primary_folds(folds):
            if partition!="oof":
                continue
            if stage=="pilot":
                if fold!="1":
                    break
                tr,va=tr[::4],va[::4]
            ids = directory/f"fold_{fold}_ids.json"
            membership = {"train":tr,"validation":va}
            if ids.exists() and json.loads(ids.read_text()) != membership:
                raise ValueError("Cached fold ID sequence changed")
            if not ids.exists():
                ids.write_text(json.dumps(membership))
            start = perf_counter()
            _, a,b = transform_design(X,cats,tr,va)
            ytr,yva = y.loc[tr].to_numpy(),y.loc[va].to_numpy()
            yt,power = boxcox(ytr)
            pca,pa,pb = project(a,b)
            print(stage,fold,len(tr),len(va),"design",a.shape,"seconds",round(perf_counter()-start,2),flush=True)
            for model in NAMES:
                for index,param in enumerate(recipes(model)[:1 if stage=="pilot" else TRIALS]):
                    if model=="pca_ridge":
                        n=dimension(pca,param["variance"])
                        train,val = pa[:,:n],pb[:,:n]
                    else:
                        train,val = a,b
                    try:
                        row = run_trial(directory,model,fold,index,param,train,val,yt,ytr,yva,power)
                    except Exception as exc:
                        with (directory/"failures.jsonl").open("a",encoding="utf8") as stream:
                            stream.write(json.dumps({"fold":fold,"model":model,"trial":index,"reason":str(exc)})+"\n")
                        raise
                    results.append(row)
                    print(stage,fold,model,index,round(row["rmsle"],6),round(row["fit_seconds"],2),flush=True)
    out = REPORTS/"pilot.csv" if stage=="pilot" else Path("reports/search_trials.csv")
    pd.DataFrame(results).to_csv(out,index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pilot","tuning"))
    study(parser.parse_args().stage)
