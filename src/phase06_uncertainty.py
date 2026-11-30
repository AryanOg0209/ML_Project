"""Paired uncertainty for transaction-aligned predictions using date blocks."""
from itertools import combinations

import numpy as np
import pandas as pd


def block_metrics(y, prediction, blocks, draws):
    """Compute each metric after reweighting transactions by sampled block count."""
    error = prediction - y
    log_error = np.log1p(prediction) - np.log1p(y)
    values = np.column_stack([np.ones(len(y)), y, y*y, abs(error), error*error, log_error*log_error])
    sums = np.zeros((draws.shape[1], values.shape[1]))
    np.add.at(sums, blocks, values)
    n, sy, sy2, l1, l2, log_l2 = (draws @ sums).T
    sst = np.maximum(sy2 - sy*sy/n, 0.)
    r2 = 1 - np.divide(l2, sst, out=np.full(sst.shape, np.nan), where=sst>0)
    return np.column_stack([np.sqrt(log_l2/n), np.sqrt(l2/n), l1/n, r2])


def paired_intervals(rows, repetitions=1000, seed=42):
    reports = []
    for partition, part in rows.groupby("partition",sort=True):
        predictions = part.pivot(index="transaction_id",columns="model",values="predicted")
        info = part[["transaction_id","sale_date","actual"]].drop_duplicates().set_index("transaction_id").loc[predictions.index]
        if len(info) != len(predictions) or not np.isfinite(predictions.to_numpy()).all():
            raise ValueError("Bootstrap predictions are incomplete or misaligned")
        # Daily dates are assigned to calendar weeks shared by all the models.
        blocks, unique = pd.factorize(info.sale_date.dt.to_period("W-SUN"), sort=True)
        total = len(unique)
        rng = np.random.default_rng(seed)
        draws = rng.multinomial(total, np.full(total,1/total), size=repetitions)
        draws = np.vstack([np.ones(total,dtype=int),draws])
        metrics = {model: block_metrics(info.actual.to_numpy(),predictions[model].to_numpy(),blocks,draws)
                   for model in predictions}
        for model, other in combinations(sorted(metrics),2):
            contrast = metrics[model]-metrics[other]
            for position, metric in enumerate(("rmsle","rmse","mae","r2")):
                observed, resampled = contrast[0,position], contrast[1:,position]
                finite = resampled[np.isfinite(resampled)]
                lo,hi = np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
                reports.append({"partition":partition,"model":model,"comparison":other,"metric":metric,
                                "difference":observed,"ci_lower":lo,"ci_upper":hi,"seed":seed,
                                "blocks":total,"resamples":repetitions,"finite_resamples":len(finite),
                                "block_unit":"calendar_week"})
    return pd.DataFrame(reports)
