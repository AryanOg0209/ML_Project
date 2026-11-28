import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_report(y_log_true, y_log_pred) -> dict:
    """Metrics in dollars (after undoing the log) plus RMSLE on the log scale."""
    yt, yp = np.expm1(y_log_true), np.expm1(y_log_pred)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "MAPE_%": float(np.mean(np.abs((yt - yp) / yt)) * 100),
        "R2": float(r2_score(yt, yp)),
        "RMSLE": float(np.sqrt(mean_squared_error(y_log_true, y_log_pred))),
    }
