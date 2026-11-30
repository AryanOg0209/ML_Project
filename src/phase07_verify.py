"""Verify and summarize the Phase 07 measurements from completed local artifacts."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase05_study import ROOT, SPLITS
from src.phase06_baseline import RUN as BASELINE_RUN
from src.phase06_uncertainty import paired_intervals
from src.phase07_benchmark import load_data, tuned_trials
from src.phase07_models import NAMES, SEEDS, THREADS, TRIALS
from src.phase07_execution import WORKERS
from src.phase07_tuning import CACHE, REPORTS, cache_fingerprint
from src.plotting import plt
from src.portability import artifact_path, matches_digest


def pooled(frame, keys):
    return (frame.assign(weighted=frame.rows*frame.rmsle**2).groupby(keys)
            .agg(weighted=("weighted","sum"),rows=("rows","sum"),fit_seconds=("fit_seconds","sum"))
            .assign(rmsle=lambda t:np.sqrt(t.weighted/t.rows)).drop(columns="weighted").reset_index())


def run():
    search_cfg=json.loads(Path("configs/phase07_search.json").read_text())
    if (search_cfg["trials_per_model"], search_cfg["seed"], search_cfg["parallel_jobs"],
            search_cfg["threads_per_estimator"]) != (TRIALS,SEEDS[0],WORKERS,THREADS):
        raise ValueError("Search execution disagrees with the versioned budget")
    trial_directory, trials = tuned_trials()
    registry=json.loads((REPORTS/"model_registry.json").read_text())
    X,y,meta,cats,folds=load_data()
    if set(registry["candidate_models"])!=set(NAMES) or registry["protected_targets_opened"]:
        raise ValueError("Incomplete development model registry")
    if registry["data_manifest_sha256"]!=digest(SPLITS/"manifest.parquet"):
        raise ValueError("Development model registry lost its split anchor")
    if not matches_digest(ROOT/"canonical_schema.csv", registry["feature_schema_sha256"]):
        raise ValueError("Development model registry lost its feature roster anchor")
    sample=X.iloc[::500].iloc[:80]
    for name,item in registry["candidate_models"].items():
        model=artifact_path(item["path"])
        if digest(model)!=item["sha256"] or not item["roundtrip_verified"]:
            raise ValueError(f"Invalid registered pipeline: {name}")
        value=joblib.load(model).predict(sample)
        if not np.isfinite(value).all() or (value<0).any():
            raise ValueError(f"Invalid serialized predictions: {name}")
    cols=["transaction_id","model","actual","predicted","partition","sale_date"]
    observations=[]
    for partition,expected in (("oof",34201),("independent_2022",22393)):
        file=artifact_path(registry["prediction_directory"])/f"{partition}.parquet"
        if digest(file)!=registry["prediction_sha256"][partition]:
            raise ValueError("Candidate cohort artifact fingerprint changed")
        frame=pd.read_parquet(file,columns=cols)
        ids=frame[frame.model.eq(NAMES[0])].transaction_id.tolist()
        for _,block in frame.groupby("model"):
            if len(block)!=expected or block.transaction_id.tolist()!=ids:
                raise ValueError("Candidate predictions mix different cohorts")
            np.testing.assert_array_equal(block.actual.to_numpy(),y.loc[ids].to_numpy())
        observations.append(frame)
    baselines=json.loads((BASELINE_RUN/"active_run.json").read_text())
    for file in BASELINE_RUN.glob(f"{baselines['run_id']}_*.parquet"):
        if digest(file)!=file.with_suffix(".sha256").read_text():
            raise ValueError("Baseline comparator changed")
        observations.append(pd.read_parquet(file,columns=cols))
    paired_intervals(pd.concat(observations,ignore_index=True)).to_csv(REPORTS/"paired_comparisons.csv",index=False)
    pca=pd.read_csv("reports/pca_sweep.csv",dtype={"threshold":str})
    if len(pca)!=60 or set(pca.threshold)!={"off","0.9","0.95","0.99"}:
        raise ValueError("Incomplete PCA comparison")
    pooled(pca,["model","threshold"]).to_csv(REPORTS/"pca_pooled.csv",index=False)
    seeds=pd.read_csv(REPORTS/"seed_stability.csv")
    seed42=pd.read_csv(REPORTS/"train_validation_gap.csv")
    if len(seeds)!=70 or set(seeds.seed)!={7,123}:
        raise ValueError("Incomplete stochastic seed comparison")
    deterministic = seed42[seed42.model.isin(["ridge","pca_ridge"])]
    pool=pooled(pd.concat([seeds,seed42,*(deterministic.assign(seed=seed) for seed in [7,123])],
                         ignore_index=True),["model","seed"])
    pool["rank"]=pool.groupby("seed").rmsle.rank()
    pool.to_csv(REPORTS/"seed_pooled.csv",index=False)
    n_alternatives=len(folds[~folds.scheme.eq("expanding_primary")][["scheme","fold"]].drop_duplicates())
    alternative=pd.read_csv(REPORTS/"alternative_validation.csv")
    if len(alternative)!=2*n_alternatives or set(alternative.model)!={"ridge","lightgbm"}:
        raise ValueError("Incomplete Phase 04 split diagnostics")
    by_scheme=alternative[["scheme","fold","model","training_rows","rows","rmsle","rmse","mae","fit_seconds"]]
    by_scheme.to_csv(REPORTS/"validation_summary.csv",index=False)
    annual=pd.read_csv(REPORTS/"training_2019_paired.csv")
    if len(annual)!=8 or set(annual.partition)!={"ridge","lightgbm"}:
        raise ValueError("Missing paired 2019 training comparison")
    raw_pipeline=pd.read_csv(REPORTS/"pipeline_sensitivities.csv")
    if len(raw_pipeline)!=25:
        raise ValueError("Pipeline sensitivity results are incomplete")
    budget=[]
    for trial_limit in (5,10,TRIALS):
        for model,block in trials[trials.trial.lt(trial_limit)].groupby("model"):
            scores=pooled(block,["trial"])
            budget.append({"model":model,"trial_limit":trial_limit,"best_rmsle":scores.rmsle.min(),
                           "search_seconds":float(block.fit_seconds.sum())})
    budget_frame=pd.DataFrame(budget)
    budget_frame.to_csv(REPORTS/"search_budget_curve.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for model,part in budget_frame.groupby("model"):
        axes[0].plot(part.trial_limit,part.best_rmsle,marker="o",label=model)
    for model,part in seed42.groupby("model"):
        ordered=part.sort_values("fold")
        axes[1].plot(ordered.fold,ordered.rmsle-ordered.train_rmsle,marker="o",label=model)
    axes[0].set(xlabel="Random trials considered",ylabel="Best pooled OOF RMSLE",title="Search budget")
    axes[1].set(xlabel="Expanding fold",ylabel="Validation minus training RMSLE",title="Selected trial fit gap")
    axes[1].legend(ncol=2,fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORTS/"search_curves.png",dpi=130)
    plt.close(fig)
    completed_at=[file.stat().st_mtime for file in trial_directory.glob("*.npz")]
    resources={"first_to_last_checkpoint_seconds": max(completed_at)-min(completed_at),
               "search_fits":len(trials),"search_seconds":float(trials.fit_seconds.sum()),
               "worker_peak_bytes":int(trials.process_peak_bytes.max()),
               "verification_peak_bytes":peak_working_set_bytes(),
               "cache_bytes":sum(item.stat().st_size for item in (CACHE/cache_fingerprint()).rglob("*") if item.is_file()),
               "parallel_jobs_maximum":WORKERS,"threads_per_fit":THREADS}
    (REPORTS/"resources.json").write_text(json.dumps(resources,indent=2)+"\n")
    progress=REPORTS/"progress.json"
    status=json.loads(progress.read_text()) if progress.exists() else {}
    status.update(completed_trials=len(trials),candidate_and_diagnostic_jobs="VERIFIED",
                  pca_assessments=len(pca),seed_assessments=len(seeds),alternative_assessments=len(alternative))
    progress.write_text(json.dumps(status,indent=2)+"\n")
    files=[Path("reports/cv_benchmark.csv"),Path("reports/pca_sweep.csv"),Path("reports/search_trials.csv"),
           *[p for p in REPORTS.glob("*") if p.is_file() and p.name!="verification.json"]]
    proof={"search_fits":len(trials),"pca_fits":len(pca),"alternative_fits":len(alternative),
           "seed_fits":len(seeds),"protected_targets_opened":False,
           "report_hashes":{str(file):digest(file) for file in files}}
    (REPORTS/"verification.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(json.dumps({k:v for k,v in proof.items() if k!="report_hashes"},indent=2))


if __name__=="__main__":
    run()
