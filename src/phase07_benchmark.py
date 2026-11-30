"""Benchmark selected pipelines, PCA, temporal diagnostics and alternate seeds."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.stats import boxcox
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase05_study import ROOT, SPLITS, development, normalized
from src.phase06_baseline import primary_folds
from src.phase07_models import NAMES, SEEDS, TRIALS, estimator
from src.phase07_pipeline import ValuationCandidate, model_complexity
from src.phase07_tuning import CACHE, REPORTS, cache_fingerprint, dimension, prediction, project, run_trial, transform_design

CANDIDATES = Path("models/nyc/phase07")


def tuned_trials():
    root = CACHE/cache_fingerprint()/"tuning"
    rows = [json.loads(file.read_text()) for file in root.glob("*.json") if "_42" in file.stem]
    frame = pd.DataFrame(rows)
    if (len(frame)!=len(NAMES)*TRIALS*5
            or set(frame.model) != set(NAMES)
            or not frame.groupby(["model","trial"]).fold.nunique().eq(5).all()):
        raise ValueError("Complete all 675 temporal search fits first")
    for cell in frame.itertuples(index=False):
        if digest(root/f"{cell.model}_{cell.fold}_{cell.trial}_42.npz")!=cell.sha256:
            raise ValueError("A tuned prediction failed its checksum")
    return root,frame


def select_best(trials):
    metrics = trials.assign(weighted=trials.rows*trials.rmsle**2).groupby(["model","trial"]).agg(
        weighted=("weighted","sum"),n=("rows","sum"),time=("inference_seconds","sum"))
    metrics["rmsle"] = np.sqrt(metrics.weighted/metrics.n)
    best = {}
    for name, block in metrics.reset_index().groupby("model"):
        index = int(block.sort_values(["rmsle","time","trial"]).iloc[0].trial)
        row = trials[trials.model.eq(name)&trials.trial.eq(index)].iloc[0]
        best[name] = {"trial":index,"params":row.params}
    return best


def forecast_rows(meta,y,ids,model,fold,partition,values):
    return meta.loc[ids,["sale_date","property_hash","price_segment","borough_name","property_type"]].assign(
        model=model,fold=fold,partition=partition,actual=y.loc[ids],predicted=values).reset_index()


def private_file(frame,path):
    temp=path.with_suffix(".tmp")
    frame.to_parquet(temp,index=False)
    temp.replace(path)
    return digest(path)


def fit_candidate(name,params,X,y,cats,tr,va,prepared,projected):
    prep,a,b = prepared
    pca,pa,pb = projected
    components = 0
    if name=="pca_ridge":
        components=dimension(pca,params["variance"])
        a,b=pa[:,:components],pb[:,:components]
    else:
        pca=None
    labels,power=boxcox(y.loc[tr].to_numpy())
    model=estimator(name,params)
    then=perf_counter()
    model.fit(a,labels)
    fit_seconds=perf_counter()-then
    candidate=ValuationCandidate(model,tuple(X.columns),tuple(cats),prep,pca,components,float(power),
                                 float(y.loc[tr].max()))
    then=perf_counter()
    pred=candidate.predict(X.loc[va])
    seconds=perf_counter()-then
    np.testing.assert_allclose(pred,prediction(model,b,power,candidate.max_train_price),rtol=5e-6,atol=1e-5)
    return candidate,pred,fit_seconds,seconds


def benchmark(X,y,meta,cats,folds):
    root,trials=tuned_trials()
    candidates=select_best(trials)
    root_out=CACHE/cache_fingerprint()/"benchmark"
    root_out.mkdir(parents=True,exist_ok=True)
    CANDIDATES.mkdir(parents=True,exist_ok=True)
    train_folds=list(primary_folds(folds))
    predictions=[]
    tr,va=train_folds[-1][2:]
    prepared=transform_design(X,cats,tr,va)
    projected=project(prepared[1],prepared[2])
    metadata={}
    for name in NAMES:
        row=candidates[name]
        for _,fold,_,ids in train_folds[:-1]:
            source=root/f"{name}_{fold}_{row['trial']}_42.npz"
            with np.load(source) as data:
                vals=data["prediction"]
            recorded=json.loads((root/f"fold_{fold}_ids.json").read_text())
            if recorded["validation"]!=ids:
                raise ValueError("OOF ID mismatch")
            predictions.append(forecast_rows(meta,y,ids,name,fold,"oof",vals))
        path=CANDIDATES/f"{cache_fingerprint()}_{name}.joblib"
        cached=root_out/f"holdout_{name}.npz"
        sidecar=cached.with_suffix(".json")
        sample=X.loc[va[::21]]
        if cached.exists() and sidecar.exists() and path.exists():
            record=json.loads(sidecar.read_text())
            if record["sha256"] != digest(path) or record["holdout_sha256"] != digest(cached) or record["trial"] != row["trial"]:
                raise ValueError(f"Invalid independent forecast cache: {name}")
            with np.load(cached) as archive:
                vals=archive["prediction"]
            restored=joblib.load(path)
            np.testing.assert_allclose(restored.predict(sample),vals[::21],rtol=1e-6,atol=1e-5)
        else:
            candidate,vals,fit_seconds,inference=fit_candidate(name,row["params"],X,y,cats,tr,va,prepared,projected)
            temp=path.with_suffix(".tmp")
            joblib.dump(candidate,temp,compress=3)
            temp.replace(path)
            restored=joblib.load(path)
            np.testing.assert_allclose(restored.predict(sample),candidate.predict(sample),rtol=1e-8,atol=1e-6)
            kind,value=model_complexity(candidate.model)
            temporary=cached.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream,prediction=vals)
            temporary.replace(cached)
            record={**row,"path":str(path),"sha256":digest(path),"size_bytes":path.stat().st_size,
                    "fit_seconds":fit_seconds,"inference_seconds":inference,"complexity_kind":kind,
                    "complexity":value,"components":candidate.components,"roundtrip_verified":True,
                    "rows":len(tr),"holdout_sha256":digest(cached)}
            temporary=sidecar.with_suffix(".tmp")
            temporary.write_text(json.dumps(record))
            temporary.replace(sidecar)
        predictions.append(forecast_rows(meta,y,va,name,"2022","independent_2022",vals))
        metadata[name]=record
        print("Round trip",name,record["fit_seconds"],record["inference_seconds"],flush=True)
    output=pd.concat(predictions,ignore_index=True)
    hashes={partition: private_file(output[output.partition.eq(partition)],root_out/f"{partition}.parquet")
            for partition in ("oof","independent_2022")}
    leaderboard=pd.DataFrame([{"partition":partition,"model":name,**valuation_metrics(frame.actual,frame.predicted)}
                             for (partition,name),frame in output.groupby(["partition","model"])])
    base=pd.read_csv("reports/baseline_benchmark.csv")
    combined=pd.concat([leaderboard.assign(branch="phase07_common"),base.assign(branch="phase06_baseline")],ignore_index=True)
    combined.sort_values(["partition","rmsle"]).to_csv("reports/cv_benchmark.csv",index=False)
    fold_scores=pd.DataFrame([{"partition":partition,"fold":fold,"model":name,**valuation_metrics(frame.actual,frame.predicted)}
                             for (partition,fold,name),frame in output.groupby(["partition","fold","model"])])
    fold_scores.to_csv(REPORTS/"fold_benchmark.csv",index=False)
    selected=trials.merge(pd.DataFrame([{"model":n,"trial":p["trial"]} for n,p in candidates.items()]),on=["model","trial"])
    selected.to_csv(REPORTS/"train_validation_gap.csv",index=False)
    package_versions={name:version(name) for name in ("scikit-learn","scipy","numpy","pandas","xgboost","lightgbm","catboost","joblib")}
    proof={"data_manifest_sha256":digest(SPLITS/"manifest.parquet"),"fold_manifest_sha256":digest(SPLITS/"folds.parquet"),
           "feature_schema_sha256":digest(ROOT/"canonical_schema.csv"),
           "model_feature_order_sha256":sha256(json.dumps(list(X.columns)).encode()).hexdigest(),
           "final_fit_train_ids_sha256":sha256(json.dumps(tr).encode()).hexdigest(),
           "independent_validation_ids_sha256":sha256(json.dumps(va).encode()).hexdigest(),
           "prediction_directory":str(root_out),"prediction_sha256":hashes,"dependencies":package_versions,
           "candidate_models":metadata,"protected_targets_opened":False,"peak_working_set_bytes":peak_working_set_bytes()}
    (REPORTS/"model_registry.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf8")
    print(leaderboard[["partition","model","rmsle","mae"]].sort_values(["partition","rmsle"]).to_string(index=False),flush=True)


def load_data():
    X,y,meta,cats,folds=development()
    return normalized(X,cats),y,meta,cats,folds


if __name__=="__main__":
    with threadpool_limits(limits=2):
        benchmark(*load_data())
