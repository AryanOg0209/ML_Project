"""Reconcile the selected Phase 08 nested forecast using saved development folds."""
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.phase03_clean import digest
from src.phase07_benchmark import load_data
from src.phase11_training import LOCK, PRIVATE, REPORTS, TOP, fit_meta, primary_folds, read, stacked, write


def reproduce():
    selection = read(LOCK)
    candidate = "huber_log_stack_top5"
    _, y, _, _, folds = load_data()
    source = Path("reports/ensemble_candidates.csv")
    expected = pd.read_csv(source).set_index("candidate").loc[candidate]
    paths, bases, parts = {}, [], []
    with threadpool_limits(limits=2):
        for part, fold, train, validation in primary_folds(folds):
            if part != "oof":
                continue
            path = PRIVATE / "development" / f"{selection['cache_key']}_{fold}_full.parquet"
            matrix = pd.read_parquet(path, columns=list(TOP))
            if matrix.index.tolist() != validation:
                raise ValueError(f"Phase 08 fold {fold} changed")
            if bases:
                stack = fit_meta(pd.concat(bases), y, TOP)
                point, _ = stacked(matrix, TOP, stack, float(y.loc[train].max()))
                parts.append(pd.Series(point, index=matrix.index))
            bases.append(matrix)
            paths[str(fold)] = digest(path)
    forecast = pd.concat(parts, verify_integrity=True)
    scores = valuation_metrics(y.loc[forecast.index], forecast)
    if len(forecast) != expected.nested_oof_rows or abs(scores["rmsle"]-expected.nested_oof_rmsle) >= 1e-7:
        raise ValueError("Reconstructed nested forecasts do not match published results")
    if abs(scores["mae"]-expected.nested_oof_mae) >= 0.1:
        raise ValueError("Reconstructed nested MAE differs from published results")
    write(REPORTS / "phase08_nested_receipt.json", {
        "candidate": candidate, "rows": len(forecast), "rmsle": scores["rmsle"], "mae": scores["mae"],
        "fold_prediction_sha256": paths, "published_summary_sha256": digest(source),
        "original_nested_parquet_byte_reproduction": False,
    })


if __name__ == "__main__":
    reproduce()
