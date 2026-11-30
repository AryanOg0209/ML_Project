"""As-of baseline predictions from checksum-bound dated reference sales."""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.phase03_clean import digest
from src.phase05_study import REPORTS
from src.phase05_historical_encoding import EVIDENCE


def dated_reference():
    proof = json.loads((REPORTS/"acris_evidence.json").read_text(encoding="utf8"))
    if digest(EVIDENCE) != proof["sha256"] or proof["protected_targets_opened"]:
        raise ValueError("Dated-reference provenance mismatch")
    evidence = pd.read_parquet(EVIDENCE).set_index("transaction_id")
    if not evidence.index.is_unique:
        raise ValueError("Duplicate dated reference transaction")
    return evidence


def location(features, metadata):
    return metadata[["sale_date", "borough_name", "property_type", "property_hash"]].join(
        features[["latitude", "longitude", "bldgarea"]])


def historical_predictions(reference, query, default, support=5):
    """Use only recorded prices available strictly before each query day."""
    if not reference.available_at.gt(reference.sale_date).all():
        raise ValueError("Invalid historical reference dates")
    ref = reference.sort_values("available_at").copy()
    out = pd.DataFrame(index=query.index, columns=["neighborhood", "comparables", "fallback", "comparable_support"])
    prior_area = np.log(ref.bldgarea.to_numpy(dtype=float))
    dates = ref.available_at.to_numpy(dtype="datetime64[ns]")
    query_dates = query.sale_date.to_numpy(dtype="datetime64[ns]")
    limits = np.searchsorted(dates, query_dates, side="left")
    prices = ref.price.to_numpy(dtype=float)
    properties = ref.property_hash.to_numpy()
    boroughs = ref.borough_name.to_numpy()
    types = ref.property_type.to_numpy()
    coordinates = ref[["latitude", "longitude"]].to_numpy(dtype=float) * [111., 84.]
    query_coordinates = query[["latitude", "longitude"]].to_numpy(dtype=float) * [111., 84.]
    valid = np.flatnonzero(np.isfinite(coordinates).all(axis=1))
    tree = cKDTree(coordinates[valid])
    borough_groups = {k: np.flatnonzero(boroughs == k) for k in pd.unique(boroughs)}
    type_groups = {k: np.flatnonzero(types == k) for k in pd.unique(types)}
    for i, row in enumerate(query.itertuples(index=False)):
        limit = limits[i]
        point = query_coordinates[i]
        near = valid[tree.query_ball_point(point, 1.2)] if np.isfinite(point).all() else np.empty(0, dtype=int)
        near = near[(near < limit) & (properties[near] != row.property_hash)]
        borough = borough_groups.get(row.borough_name, np.empty(0, dtype=int))
        typed = type_groups.get(row.property_type, np.empty(0, dtype=int))
        global_prior = np.arange(limit)
        choices = (
            ("neighborhood", near[(boroughs[near] == row.borough_name) & (types[near] == row.property_type)]),
            ("borough_type", borough[types[borough] == row.property_type]),
            ("borough", borough), ("property_type", typed), ("prior_global", global_prior),
        )
        global_prior = global_prior[properties[global_prior] != row.property_hash]
        price, level = (np.median(prices[global_prior]), "thin_prior_global") if len(global_prior) else (default, "fixed_no_history")
        for label, ids in choices:
            ids = ids[(ids < limit) & (properties[ids] != row.property_hash)]
            if len(ids) >= support:
                price, level = np.median(prices[ids]), label
                break
        eligible = near[(boroughs[near] == row.borough_name) & (types[near] == row.property_type)]
        area = float(row.bldgarea)
        if area > 0 and np.isfinite(area) and len(eligible):
            area_distance = np.abs(prior_area[eligible] - np.log(area))
            keep = np.isfinite(area_distance) & (area_distance <= np.log(2.))
            eligible = eligible[keep]
            distance = np.linalg.norm(coordinates[eligible] - point, axis=1) + .35 * area_distance[keep]
            eligible = eligible[np.argsort(distance, kind="stable")[:15]]
        else:
            eligible = np.empty(0, dtype=int)
        comparable = np.median(prices[eligible]) if len(eligible) >= support else price
        out.iloc[i] = price, comparable, level, len(eligible)
    return out.astype({"neighborhood": float, "comparables": float, "comparable_support": int})
