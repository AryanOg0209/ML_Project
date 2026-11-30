"""Public-record, price-before-cutoff comparable sales for Phase 11."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.phase03_clean import digest
from src.phase05_historical_encoding import EVIDENCE


@dataclass
class ComparableIndex:
    reference: pd.DataFrame
    rules: dict
    method: str

    def __post_init__(self):
        coordinates = self.reference[["latitude", "longitude"]].to_numpy(float) * [111., 84.]
        self.coordinates = coordinates
        self.tree = cKDTree(coordinates)
        area = np.log(self.reference.bldgarea[self.reference.bldgarea.gt(0)])
        year = self.reference.yearbuilt.dropna()
        self.area_scale = max(np.log(1.25), float(area.quantile(.75) - area.quantile(.25))) if len(area) else np.log(2)
        self.year_scale = max(25., float(year.quantile(.75) - year.quantile(.25))) if len(year) else 50.

    def find(self, property_data, date, borough, property_type, property_hash=None, transaction_id=None):
        if property_hash is None:
            return []
        point = np.asarray([property_data.latitude, property_data.longitude], dtype=float) * [111., 84.]
        area, year = property_data.bldgarea, property_data.yearbuilt
        if not np.isfinite(point).all() or not np.isfinite(area) or area <= 0:
            return []
        near = self.tree.query_ball_point(point, self.rules["comparable_radius_km"])
        frame = self.reference.iloc[near].copy()
        frame["geo_km"] = np.linalg.norm(self.coordinates[near] - point, axis=1)
        frame["relative_size"] = abs(np.log(frame.bldgarea / area))
        frame["year_gap"] = abs(frame.yearbuilt - year)
        eligible = frame[
            frame.available_at.lt(date) & frame.sale_date.lt(date)
            & frame.sale_date.ge(date - pd.Timedelta(days=self.rules["comparable_max_age_days"]))
            & frame.borough_name.eq(borough) & frame.property_type.eq(property_type)
            & frame.property_hash.ne(property_hash) & frame.index.to_series().ne(transaction_id).fillna(True)
            & frame.relative_size.le(np.log(2)) & (frame.year_gap.le(65) | frame.year_gap.isna())
        ].copy()
        if len(eligible) < self.rules["minimum_comparables"]:
            return []
        gap = eligible.year_gap.fillna(40) / self.year_scale
        size = eligible.relative_size / self.area_scale
        distance = eligible.geo_km / self.rules["comparable_radius_km"]
        if self.method == "manhattan":
            eligible["score"] = distance + 0.35 * size + 0.15 * gap
        else:
            eligible["score"] = np.sqrt(distance**2 + (0.35 * size)**2 + (0.15 * gap)**2)
        return [{"sale_date": row.sale_date.date().isoformat(),
                 "observable_date": row.available_at.date().isoformat(),
                 "sale_price_usd": float(row.price), "distance_km": float(row.geo_km),
                 "building_area_sqft": float(row.bldgarea), "similarity_distance": float(row.score)}
                for row in eligible.sort_values(["score", "sale_date"], kind="stable").head(15).itertuples()]


def fit_reference(X, y, meta, ids, rules, reports, output, fold_ids, expected):
    """Use an exact recovered reference or a separately audited publisher refresh."""
    if not EVIDENCE.is_file() or digest(EVIDENCE) != expected:
        raise ValueError("No checksum-verified ACRIS comparable reference")
    evidence = pd.read_parquet(EVIDENCE).set_index("transaction_id", verify_integrity=True)
    ref_ids = ids.intersection(evidence.index)
    ref = meta.loc[ref_ids, ["sale_date", "borough_name", "property_type", "property_hash"]].join(
        X.loc[ref_ids, ["latitude", "longitude", "bldgarea", "yearbuilt"]]).join(evidence[["available_at"]])
    ref = ref.assign(price=y.loc[ref.index]).dropna(subset=["latitude", "longitude", "bldgarea"])
    if not ref.available_at.gt(ref.sale_date).all() or not ref.price.gt(0).all():
        raise ValueError("Invalid dated reference observations")
    output = Path(output)
    ref.to_parquet(output)
    results = []
    for method in ("euclidean", "manhattan"):
        for name, tr, va in fold_ids:
            index = ComparableIndex(ref.loc[ref.index.intersection(tr)], rules, method)
            estimates = []
            errors = []
            support = []
            for identity in va[::16]:
                row = meta.loc[identity]
                items = index.find(X.loc[identity], row.sale_date, row.borough_name,
                                   row.property_type, row.property_hash, identity)
                if items:
                    pred = np.median([item["sale_price_usd"] for item in items])
                    estimates.append(np.log1p(pred) - np.log1p(y.loc[identity]))
                    errors.append(abs(pred - y.loc[identity]))
                    support.append(len(items))
            results.append({"method": method, "fold": name, "sample": len(va[::16]),
                            "matched": len(estimates), "rmsle": np.sqrt(np.mean(np.square(estimates))) if estimates else np.nan,
                            "mae_usd": np.mean(errors) if errors else np.nan,
                            "mean_returned": np.mean(support) if support else np.nan})
    frame = pd.DataFrame(results)
    frame.to_csv(reports / "comparable_distances.csv", index=False)
    ranked = frame[frame.matched.gt(0)].assign(weighted=lambda df: df.matched * df.rmsle**2)
    totals = ranked.groupby("method")[["weighted", "matched"]].sum()
    if totals.empty:
        raise ValueError("No observed comparable support in development")
    return (totals.weighted / totals.matched).idxmin(), len(ref)
