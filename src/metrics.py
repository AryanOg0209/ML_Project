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


def valuation_metrics(actual, predicted):
    """Evaluate aligned nominal-dollar sales under the NYC target contract."""
    y, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if (y.ndim != 1 or y.shape != p.shape or len(y) == 0 or not np.isfinite(y).all()
            or not np.isfinite(p).all() or (y <= 0).any() or (p < 0).any()):
        raise ValueError("Expected aligned positive actuals and finite nonnegative dollar predictions")
    error = p - y
    absolute = np.abs(error)
    relative = absolute / y
    squared = np.square(error)
    variation = np.square(y - y.mean()).sum()
    log_squared = np.square(np.log1p(p) - np.log1p(y))
    return {
        "rows": len(y), "mae": absolute.mean(), "rmse": np.sqrt(squared.mean()),
        "r2": 1 - squared.sum() / variation if variation else np.nan,
        "mape_pct": 100 * relative.mean(), "mdape_pct": 100 * np.median(relative),
        "rmsle": np.sqrt(log_squared.mean()), "bias": error.mean(), "median_bias": np.median(error),
        "median_absolute_error": np.median(absolute), "absolute_error_p90": np.quantile(absolute, .90),
        "absolute_error_p95": np.quantile(absolute, .95), "within_5pct": (relative <= .05).mean(),
        "within_10pct": (relative <= .10).mean(), "within_20pct": (relative <= .20).mean(),
        "underprediction_rate": (error < 0).mean(), "overprediction_rate": (error > 0).mean(),
        "zero_predictions": int((p == 0).sum()),
    }
