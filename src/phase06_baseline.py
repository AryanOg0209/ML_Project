"""Run and evaluate identical-fold NYC baselines without protected labels."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from scipy.stats import boxcox
from scipy.special import boxcox as forward_boxcox

from src.metrics import valuation_metrics
from src.phase03_clean import digest
from src.phase05_study import SPLITS, development, normalized, preprocessor, transform_target
from src.phase06_history import dated_reference, historical_predictions, location

RUN = Path("data/processed/nyc/phase06")
REPORTS = Path("reports/phase06")
CONFIG = Path("configs/phase05_preprocessing.json")
MODELS = ("global_mean", "global_median", "local_median", "comparables", "core_ols", "full_ridge")
CORE = ("lotarea", "bldgarea", "yearbuilt", "latitude", "longitude", "bldgclass")
SEED = 42


def primary_folds(folds):
    selected = folds[folds.scheme.eq("expanding_primary")]
    for name, part in selected.groupby("fold", sort=True):
        yield "oof", str(name), *(part.loc[part.assignment.eq(kind), "transaction_id"].tolist()
                                  for kind in ("train", "validation"))
    population = pd.read_parquet(SPLITS/"manifest.parquet", columns=["transaction_id","role","purge_reason"])
    population = population[population.purge_reason.eq("")]
    yield "independent_2022", "2022", *(population.loc[population.role.eq(kind), "transaction_id"].tolist()
                                        for kind in ("train", "validation"))


def matrix(X, y, cats, tr, va, fields, method, target, configuration):
    selected = list(fields)
    prep = preprocessor(X.loc[tr, selected], [c for c in cats if c in selected],
                        configuration["numeric_imputation"], configuration["nominal_encoder"],
                        configuration["missing_indicators"])
    arr = prep.fit_transform(X.loc[tr, selected])
    labels, inverse = transform_target(y.loc[tr], target)
    model = method.fit(arr, labels)
    predicted = model.predict(prep.transform(X.loc[va, selected]))
    return inverse(predicted)


def run_baseline():
    RUN.mkdir(parents=True, exist_ok=True)
    configuration = json.loads(CONFIG.read_text(encoding="utf8"))
    X, y, meta, cats, folds = development()
    X = normalized(X, cats)
    points = location(X, meta)
    evidence = dated_reference()
    key = json.dumps({str(file): digest(file) for file in
                      (Path(__file__), Path("src/phase06_history.py"), Path("src/phase05_study.py"), CONFIG,
                       SPLITS/"manifest.parquet", SPLITS/"folds.parquet",
                       Path("reports/phase05/acris_evidence.json"))}, sort_keys=True)
    from hashlib import sha256
    run_id = sha256(key.encode()).hexdigest()[:16]
    for partition, name, tr, va in primary_folds(folds):
        out = RUN/f"{run_id}_{partition}_{name}.parquet"
        hashfile = out.with_suffix(".sha256")
        if out.exists() and hashfile.exists():
            if digest(out) != hashfile.read_text():
                raise ValueError(f"Corrupt cached fold {name}")
            print("Cached", partition, name, flush=True)
            continue
        ytr = y.loc[tr]
        refs = evidence.index.intersection(tr)
        reference = points.loc[refs].join(evidence[["available_at"]]).assign(price=y.loc[refs])
        now = perf_counter()
        history = historical_predictions(reference, points.loc[va], 500000.)
        shared_time = perf_counter() - now
        # The forward scale comes from this exact training set. Use one common
        # power to score every model's transformed-dollar outputs.
        _, power = boxcox(ytr.to_numpy())
        predictors = {
            "global_mean": lambda: np.repeat(float(ytr.mean()), len(va)),
            "global_median": lambda: np.repeat(float(ytr.median()), len(va)),
            "local_median": lambda: history.neighborhood.values,
            "comparables": lambda: history.comparables.values,
            "core_ols": lambda: matrix(X, y, cats, tr, va, CORE, LinearRegression(), "raw", configuration),
            "full_ridge": lambda: matrix(X, y, cats, tr, va, X.columns, Ridge(alpha=10, solver="lsqr"),
                                         configuration["training_target"], configuration),
        }
        frame = meta.loc[va, ["sale_date","property_hash","price_segment","borough_name","property_type"]]
        frame = frame.assign(run_id=run_id, partition=partition, fold=name, actual=y.loc[va], train_rows=len(tr),
                             boxcox_power=power, reference_rows=len(refs)).reset_index()
        rows = []
        for model, prediction in predictors.items():
            start = perf_counter()
            pred = prediction()
            elapsed = perf_counter() - start
            valuation_metrics(frame.actual, pred)
            row = frame.assign(model=model, predicted=pred, error=pred-frame.actual,
                               transformed_actual=forward_boxcox(frame.actual, power),
                               transformed_prediction=forward_boxcox(np.maximum(pred, 1.), power),
                               fit_and_score_seconds=elapsed, history_shared_seconds=0.)
            if model in {"local_median","comparables"}:
                row = row.assign(fallback=history.fallback.values, comparable_support=history.comparable_support.values,
                                 history_shared_seconds=shared_time)
            rows.append(row)
        tmp = out.with_suffix(".tmp")
        pd.concat(rows, ignore_index=True).to_parquet(tmp, index=False)
        tmp.replace(out)
        hashfile.write_text(digest(out))
        print(partition, name, len(tr), len(va), len(refs), round(shared_time, 2), flush=True)
    index = RUN/"active_run.json"
    index.write_text(json.dumps({"run_id":run_id,"input_digests":json.loads(key)}, indent=2), encoding="utf8")


def evaluation_data():
    manifest = json.loads((RUN/"active_run.json").read_text(encoding="utf8"))
    run_id = manifest["run_id"]
    for file, expected in manifest["input_digests"].items():
        if digest(Path(file)) != expected:
            raise ValueError(f"Input changed after baseline run: {file}")
    blocks = []
    _, truth, _, _, folds = development()
    for partition, name, train, ids in primary_folds(folds):
        path = RUN/f"{run_id}_{partition}_{name}.parquet"
        if digest(path) != path.with_suffix(".sha256").read_text():
            raise ValueError(f"Invalid predictions hash: {path.name}")
        fold = pd.read_parquet(path)
        if (set(fold.model) != set(MODELS) or set(fold.partition) != {partition}
                or set(fold.fold) != {name} or set(fold.train_rows) != {len(train)}):
            raise ValueError(f"Invalid score cohort: {path.name}")
        for _, part in fold.groupby("model"):
            if part.transaction_id.tolist() != ids:
                raise ValueError(f"Prediction IDs differ from the frozen order: {path.name}")
            if not np.array_equal(part.actual.to_numpy(), truth.loc[ids].to_numpy()):
                raise ValueError(f"Actual labels are misaligned: {path.name}")
        blocks.append(fold)
    return pd.concat(blocks, ignore_index=True)


def measure(frame):
    result = valuation_metrics(frame.actual, frame.predicted)
    result["boxcox_rmse"] = np.sqrt(np.mean(np.square(frame.transformed_prediction - frame.transformed_actual)))
    return result


def evaluate():
    from src.phase06_uncertainty import paired_intervals

    REPORTS.mkdir(parents=True, exist_ok=True)
    rows = evaluation_data()
    groups = ["partition", "model"]
    fold_summary = pd.DataFrame([{**dict(zip(groups+["fold"],key)), **measure(block)}
                                 for key, block in rows.groupby(groups+["fold"])])
    fold_summary.to_csv(REPORTS/"fold_metrics.csv", index=False)
    by_segment = pd.DataFrame([{**dict(zip(groups+["price_segment"],key)), **measure(block)}
                               for key, block in rows.groupby(groups+["price_segment"], observed=True)])
    by_segment.to_csv(REPORTS/"segment_errors.csv", index=False)
    aggregate = pd.DataFrame([{**dict(zip(groups,key)), **measure(block)}
                              for key, block in rows.groupby(groups)])
    aggregate.sort_values(["partition","rmsle"]).to_csv(Path("reports/baseline_benchmark.csv"), index=False)
    fold_summary.groupby(groups)[["rmsle","rmse","mae","r2"]].agg(["mean","std"]).to_csv(REPORTS/"fold_summary.csv")
    rows[rows.model.isin(["local_median","comparables"])].groupby(
        ["partition","fold","model","borough_name","fallback"],dropna=False).size().rename("rows").to_csv(REPORTS/"historical_fallbacks.csv")
    rows.groupby(["partition","fold","model"])[["fit_and_score_seconds","history_shared_seconds"]].first().to_csv(
        REPORTS/"runtime.csv")
    paired_intervals(rows).to_csv(REPORTS/"paired_intervals.csv",index=False)
    proof = {"prediction_cohorts": rows.groupby(["partition","model"]).size().unstack().to_dict(),
             "reports": {str(file):digest(file) for file in [Path("reports/baseline_benchmark.csv"),*REPORTS.glob("*.csv")]},
             "protected_targets_opened": False}
    print(aggregate[["partition","model","rows","rmsle","rmse","mae"]].sort_values(["partition","rmsle"]).to_string(index=False))
    (REPORTS/"verification.json").write_text(json.dumps(proof,indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("baseline","evaluate"))
    args = parser.parse_args()
    (run_baseline if args.action=="baseline" else evaluate)()
