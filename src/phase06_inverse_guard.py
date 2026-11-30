"""Document inverse-domain sensitivity without rerunning cached estimators."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import boxcox

from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase05_study import development
from src.phase06_baseline import REPORTS, RUN, evaluation_data, measure, primary_folds


def guard_prediction(prediction, training_price):
    """Apply an upper bound learned from the training labels only."""
    return np.minimum(np.asarray(prediction), float(np.max(training_price)))


def run():
    X, y, _, _, folds = development()
    data = evaluation_data()
    records = []
    for partition, name, train, val in primary_folds(folds):
        raw = data[data.model.eq("full_ridge") & data.partition.eq(partition) & data.fold.eq(name)]
        cap = float(y.loc[train].max())
        guarded = guard_prediction(raw.predicted, y.loc[train])
        capped = raw.assign(predicted=guarded, transformed_prediction=boxcox(guarded, raw.boxcox_power),
                            error=guarded-raw.actual)
        row = {"partition":partition,"fold":name,"maximum_training_price":cap,
               "raw_maximum_prediction":raw.predicted.max(),"guarded_forecasts":int((raw.predicted>cap).sum()),
               "actuals_above_training_maximum":int((raw.actual>cap).sum())}
        for label, frame in [("uncapped", raw), ("guarded", capped)]:
            records.append({**row,"variant":label,**measure(frame)})
    out = REPORTS/"inverse_risk.csv"
    pd.DataFrame(records).to_csv(out,index=False)
    path = REPORTS/"verification.json"
    proof = json.loads(path.read_text(encoding="utf8"))
    proof["reports"][str(out)] = digest(out)
    resource = REPORTS/"resources.json"
    resource.write_text(json.dumps({
        "evaluation_and_guard_peak_working_set_bytes": peak_working_set_bytes(),
        "prediction_cache_bytes": sum(f.stat().st_size for f in RUN.glob("*") if f.is_file()),
        "baseline_process_peak_working_set_bytes": None,
        "caveat": "Baseline fit process peak was unavailable. Windows sampling observed the venv launcher; this report measures the completed Python evaluation and guard process directly."
    },indent=2)+"\n",encoding="utf8")
    proof["reports"][str(resource)] = digest(resource)
    manifest = json.loads((RUN/"active_run.json").read_text(encoding="utf8"))
    proof["run_id"] = manifest["run_id"]
    proof["prediction_sha256"] = {f.name: digest(f) for f in RUN.glob(f"{manifest['run_id']}_*.parquet")}
    proof["active_split_records"] = 101049
    proof["feature_count"] = X.shape[1]
    for filename, signature in proof["reports"].items():
        if digest(Path(filename)) != signature:
            raise ValueError(f"Report failed hash check: {filename}")
    path.write_text(json.dumps(proof,indent=2)+"\n",encoding="utf8")
    print(pd.DataFrame(records)[["partition","fold","variant","guarded_forecasts","raw_maximum_prediction","rmsle","rmse"]].to_string(index=False))


if __name__ == "__main__":
    run()
