"""Log1p-scale split conformal intervals and post-valuation discrepancies."""
from math import ceil, isfinite

import numpy as np
import pandas as pd

METHODS = ("global", "adaptive", "borough", "signed_empirical")


def conformal_quantile(scores, coverage):
    scores = np.asarray(scores, dtype=float)
    if not 0 < coverage < 1 or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid calibration scores or nominal coverage")
    k = ceil((len(scores) + 1) * coverage)
    return float(np.partition(scores, k - 1)[k - 1]) if k <= len(scores) else None


def fit_intervals(frame, rules):
    if frame.empty:
        raise ValueError("Empty calibration cohort")
    residual = np.log1p(frame.actual) - np.log1p(frame.point)
    if not np.isfinite(residual).all() or (frame.actual <= 0).any() or (frame.point <= 0).any():
        raise ValueError("Calibration requires finite positive prices")
    absolute = residual.abs()
    scale = rules["adaptive_floor"] + frame.spread
    level = rules["coverage"]
    tail = (1 - level) / 2
    offsets = np.quantile(residual, [tail, 1 - tail])
    return {
        "rows": len(frame), "coverage": level,
        "global": conformal_quantile(absolute, level),
        "adaptive": conformal_quantile(absolute / scale, level),
        "borough": {
            str(region): conformal_quantile(absolute.loc[group.index], level)
            for region, group in frame.groupby("borough_name") if len(group) >= rules["minimum_segment_rows"]
        },
        "borough_rows": {str(region): len(group) for region, group in frame.groupby("borough_name")},
        "signed_empirical": [float(min(0, offsets[0])), float(max(0, offsets[1]))],
    }


def bounds(frame, parameters, method, rules):
    center = np.log1p(frame.point.to_numpy(float))
    if method == "signed_empirical":
        low, high = parameters[method]
    elif method in METHODS:
        q = parameters["global"]
        if q is None:
            return np.zeros(len(frame)), np.full(len(frame), np.inf)
        if method == "adaptive" and parameters["adaptive"] is not None:
            q = parameters["adaptive"] * (rules["adaptive_floor"] + frame.spread.to_numpy(float))
        if method == "borough":
            q = frame.borough_name.map(parameters["borough"]).fillna(q).to_numpy(float)
        low, high = -q, q
    else:
        raise ValueError(f"Unknown interval method: {method}")
    with np.errstate(over="ignore"):
        return np.maximum(0, np.expm1(center + low)), np.expm1(center + high)


def discrepancy(point, observed, low, high, warned, threshold, price_kind="sale"):
    if price_kind not in {"sale", "listing"} or not isfinite(observed) or observed <= 0:
        raise ValueError("Supply a positive sale or listing amount in USD")
    if not isfinite(point) or point <= 0:
        raise ValueError("Discrepancy requires a finite positive valuation")
    gap = observed - point
    relative = gap / point
    status = "within_estimated_range"
    if warned or not isfinite(high):
        status = "review_required"
    elif observed > high and relative > threshold:
        status = "potentially_above_estimate"
    elif observed < low and relative < -threshold:
        status = "potentially_below_estimate"
    elif observed > high or observed < low:
        status = "outside_interval_below_practical_threshold"
    residual = np.log1p(observed) - np.log1p(point)
    half_width = (np.log1p(high) - np.log1p(point) if residual >= 0
                  else np.log1p(point) - np.log1p(low))
    return {"status": status, "price_kind": price_kind, "gap_usd": gap,
            "gap_percent_of_estimate": 100 * relative,
            "standardized_discrepancy": float(abs(residual) / half_width)
            if isfinite(half_width) and half_width > 0 else None}


def evaluation(frame, parameters, rules, period):
    if frame.empty:
        return []
    by_dollars = pd.cut(frame.actual, [0, 25000, 2000000, np.inf], include_lowest=True,
                        labels=["low_25k_or_less", "other", "luxury_over_2m"])
    groups = {"overall": pd.Series("all", index=frame.index),
              "borough": frame.borough_name, "property_type": frame.property_type,
              "sale_quarter": frame.sale_date.dt.to_period("Q").astype(str),
              "actual_price_diagnostic_only": by_dollars}
    if "warned" in frame:
        groups["ood"] = frame.warned.map({True: "warned", False: "unwarned"})
    result = []
    for method in METHODS:
        low, high = bounds(frame, parameters, method, rules)
        y = frame.actual.to_numpy(float)
        rows = frame.assign(covered=(y >= low) & (y <= high), width=high-low,
                            below=y < low, above=y > high)
        for group, keys in groups.items():
            for key, item in rows.groupby(keys, observed=True):
                result.append({
                    "period": period, "method": method, "group": group, "segment": key, "rows": len(item),
                    "coverage": item.covered.mean(), "mean_width_usd": item.width.mean(),
                    "median_width_usd": item.width.median(), "below": item.below.mean(), "above": item.above.mean(),
                    "median_point_bias_usd": (item.point - item.actual).median(),
                })
    return result
