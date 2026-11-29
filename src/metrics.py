"""Regression metrics on both the log scale and the original dollar scale."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_report(y_log, p_log) -> dict:
    y_log, p_log = np.asarray(y_log), np.asarray(p_log)
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    return {
        "RMSLE": float(np.sqrt(mean_squared_error(y_log, p_log))),
        "R2_log": float(r2_score(y_log, p_log)),
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
        "MdAPE_%": float(np.median(ape) * 100),
        "MAPE_%": float(np.mean(ape) * 100),
        "Within_10%": float(np.mean(ape <= 0.10) * 100),
        "Within_20%": float(np.mean(ape <= 0.20) * 100),
    }


def segment_report(te: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """Errors by price band, property type, borough, test year and repeat vs first sale."""
    y = te["logp"].values
    q10, q50, q90 = np.quantile(y, [0.1, 0.5, 0.9])
    band = np.select([y < q10, y < q50, y < q90], ["Bottom 10%", "10-50%", "50-90%"], "Top 10%")
    segs = {"price band": band, "property type": te["ptype"].values,
            "borough": te["borough_name"].values, "test year": te["sale_date"].dt.year.values,
            "repeat sale": np.where(te["is_repeat_sale"].values == 1, "repeat", "first in data")}
    rows = []
    for name, p in preds.items():
        for st, lab in segs.items():
            for s in pd.unique(lab):
                k = lab == s
                r = regression_report(y[k], np.asarray(p)[k])
                rows.append({"model": name, "segment_type": st, "segment": str(s), "n": int(k.sum()),
                             **{m: r[m] for m in ("RMSLE", "MdAPE_%", "MAE", "R2_log")},
                             "bias_%": float(np.median(np.exp(np.asarray(p)[k] - y[k]) - 1) * 100)})
    return pd.DataFrame(rows)
