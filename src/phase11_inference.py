"""Validated, version-bound inference shared by CLI and later serving surfaces."""
from dataclasses import asdict, dataclass, replace
from datetime import date
from math import isfinite
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.phase03_clean import digest, policy_digest
from src.phase10_robustness import OODDetector, VALID_BOROUGHS, recompute_dependent_features
from src.phase11_comparables import ComparableIndex
from src.phase11_intervals import bounds, discrepancy
from src.phase11_training import LOCK, MODELS, REPORTS, RULES, base_predictions, canonical_digest, design, geometry_mask, read

PROPERTY_TYPES = {"single_family", "two_family", "three_family"}


def verify_lock(path=LOCK):
    metadata = read(path)
    fingerprint = metadata.pop("lock_sha256", None)
    if (policy_digest(metadata) != fingerprint or metadata.get("calibration_targets_opened") is not False
            or metadata.get("final_targets_opened") is not False):
        raise ValueError("Incorrect or contaminated model lock")
    for file, expected in metadata["source_hashes"].items():
        if canonical_digest(file) != expected:
            raise ValueError(f"Locked code changed: {file}")
    if canonical_digest(RULES) != metadata["rules_canonical_sha256"]:
        raise ValueError("Locked inference rules changed")
    for file, expected in metadata["artifacts"].items():
        actual = canonical_digest(file) if file.endswith(".json") else digest(Path(file))
        if actual != expected:
            raise ValueError(f"Locked serving artifact changed: {file}")
    if read(MODELS / "metadata.json") != metadata:
        raise ValueError("Serving metadata and predictor lock disagree")
    return {**metadata, "lock_sha256": fingerprint}


@dataclass(frozen=True)
class Request:
    valuation_date: date
    borough: str
    property_type: str
    fields: dict
    mode: str = "limited"
    parcel_hash: str | None = None
    observed_price_usd: float | None = None
    observed_price_kind: str = "sale"
    bbl: str | None = None
    source_available_on: date | None = None


@dataclass(frozen=True)
class Valuation:
    version: str
    run_id: str
    data_id: str
    predictor: str
    valuation_date: str
    currency: str
    area_unit: str
    input_mode: str
    estimate_usd: float
    interval_usd: tuple[float, float] | None
    nominal_level: float
    interval_method: str
    missing_features: list[str]
    ood_status: str
    warnings: list[str]
    model_disagreement_log1p: float | None
    discrepancy: dict | None
    comparable_sales: list[dict]
    comparable_status: str
    explanation: str
    explanation_scale: str
    explanation_quality: str


class ServingBundle:
    def __init__(self, calibrated=True):
        self.lock = verify_lock()
        self.rules = self.lock["rules"]
        self.policy = read(MODELS / "fitted_policy.json")
        self.models = {
            name: joblib.load(MODELS / f"{self.lock['variant']}_{name}.joblib")
            for name in self.lock["constituents"]
        }
        self.limited = (joblib.load(MODELS / "limited_gbm.joblib")
                        if self.lock["limited"] == "limited_gbm" else None)
        self.detector = OODDetector(**self.policy["ood"])
        self.comparables = None
        if self.lock.get("comparable_reference"):
            record = self.lock["comparable_reference"]
            self.comparables = ComparableIndex(pd.read_parquet(record["path"]), self.rules, record["method"])
        self.intervals = None
        if calibrated:
            record = read(REPORTS / "calibration_binding.json")
            path = MODELS / "interval_parameters.json"
            if record["predictor_lock_sha256"] != self.lock["lock_sha256"] or canonical_digest(path) != record["parameters_sha256"]:
                raise ValueError("Calibration and predictor versions differ")
            self.intervals = read(path)

    def prepare(self, raw, metadata, mode):
        if mode not in {"full", "limited"}:
            raise ValueError("Unknown input mode")
        schema = self.lock["raw_feature_schema"]
        x = raw.reindex(columns=schema).copy()
        categories = self.lock["categories"]
        x["valuation_month"] = metadata.sale_date.dt.month.astype(str)
        for field in x:
            if field not in categories:
                x[field] = pd.to_numeric(x[field], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if mode == "limited":
            keep = set(self.rules["limited_fields"]) | {"valuation_month"}
            x.loc[:, ~x.columns.isin(keep)] = np.nan
        return recompute_dependent_features(x)

    def score(self, raw, metadata, mode):
        x = self.prepare(raw, metadata, mode)
        if mode == "limited" and self.limited is not None:
            selected = design(x, "limited", self.rules)
            point = np.maximum(self.limited.predict(selected), 1.)
            spread = np.zeros(len(x))
            components = None
        else:
            selected = design(x, self.lock["variant"], self.rules)
            components = base_predictions(self.models, selected)
            log = np.log1p(components)
            spread = log.std(axis=1, ddof=0).to_numpy()
            meta = self.policy["meta"]
            point = components.iloc[:, 0].to_numpy() if meta is None else np.expm1(np.clip(
                log.to_numpy() @ meta["weights"] + meta["intercept"], np.log1p(1.),
                np.log1p(self.policy["max_training_price"])))
        if not np.isfinite(point).all() or (point <= 0).any():
            raise ValueError("Estimator produced an unusable price")
        screening = x if mode == "full" else x.loc[:, [*self.rules["limited_fields"], "valuation_month"]]
        flags = self.detector.evaluate(screening, metadata, components)
        flags["flag_missing_location"] = x[["latitude", "longitude"]].isna().any(axis=1)
        flags["flag_rare_borough_type"] = ~(
            metadata.borough_name.astype(str) + "/" + metadata.property_type.astype(str)
        ).isin(self.policy["supported_borough_types"])
        grid = np.floor(x[["latitude", "longitude"]] / .02).astype("Int64").astype(str)
        cell = metadata.borough_name.astype(str) + "/" + grid.latitude + "/" + grid.longitude
        flags["flag_thin_spatial_support"] = ~cell.isin(self.policy["supported_spatial_cells"])
        flags["flag_geometry_sensitive"] = geometry_mask(x, self.rules)
        flags["flag_numerical_boundary"] = (point <= 1.01) | (point >= 0.99999 * self.policy["max_training_price"])
        flags["is_ood_warned"] = flags.filter(regex="^flag_").any(axis=1)
        return metadata.assign(point=point, spread=spread), flags, selected


def predict_price(bundle, request):
    if type(request.valuation_date) is not date or request.mode not in {"full", "limited"}:
        raise ValueError("Use a calendar valuation date and a supported input mode")
    date_text = request.valuation_date.isoformat()
    lock, rules = bundle.lock, bundle.rules
    if not lock["training_max_date"] < date_text <= rules["maximum_valuation_date"]:
        raise ValueError("Valuation date outside the locked retrospective window")
    if request.borough not in VALID_BOROUGHS or request.property_type not in PROPERTY_TYPES:
        raise ValueError("Property outside the supported NYC residential scope")
    if request.mode == "full" and (type(request.source_available_on) is not date
                                   or request.source_available_on > request.valuation_date):
        raise ValueError("Full mode requires certified point-in-time input availability")
    accept = set(rules["limited_fields"] if request.mode == "limited" else lock["raw_feature_schema"])
    if set(request.fields) - accept:
        raise ValueError("Unexpected predictor field")
    fields = request.fields
    for key in ("lotarea", "bldgarea", "unitsres", "numfloors", "yearbuilt", "latitude", "longitude"):
        if key not in fields or fields[key] is None:
            continue
        raw = fields[key]
        if isinstance(raw, bool) or not isinstance(raw, (float, int)) or not isfinite(raw):
            raise ValueError(f"{key} must be a finite number in the documented units")
        if key in {"lotarea", "bldgarea", "numfloors"} and raw <= 0:
            raise ValueError(f"{key} must be positive")
        if key == "unitsres" and raw not in {1, 2, 3}:
            raise ValueError("Residential units must be 1, 2 or 3")
        if key == "yearbuilt" and (raw % 1 or not 1600 <= raw <= request.valuation_date.year):
            raise ValueError("Invalid construction year")
        if key == "latitude" and not 40.4 <= raw <= 41.0 or key == "longitude" and not -74.3 <= raw <= -73.65:
            raise ValueError("Coordinates outside the supported NYC region")
    if fields.get("bldgarea") is None or fields.get("lotarea") is None:
        raise ValueError("Supply both building and lot area in square feet")
    import re

    parcel_hash = request.parcel_hash
    if parcel_hash is not None and not re.fullmatch(r"[0-9a-f]{64}", parcel_hash):
        raise ValueError("Invalid resolved parcel key")
    if request.bbl is not None:
        from src.phase04_split import stable_hash

        prefix = {"manhattan": "1", "bronx": "2", "brooklyn": "3", "queens": "4", "staten_island": "5"}
        if not re.fullmatch(prefix[request.borough] + r"[0-9]{9}", request.bbl):
            raise ValueError("BBL and borough disagree")
        resolved = stable_hash(request.bbl)
        if parcel_hash is not None and parcel_hash != resolved:
            raise ValueError("Parcel keys disagree")
        parcel_hash = resolved
    meta = pd.DataFrame({"sale_date": [pd.Timestamp(date_text)], "borough_name": [request.borough],
                         "property_type": [request.property_type]})
    raw = pd.DataFrame([request.fields])
    points, flags, selected = bundle.score(raw, meta, request.mode)
    point = float(points.point.iloc[0])
    warnings = [column.removeprefix("flag_") for column in flags.filter(regex="^flag_") if flags[column].iloc[0]]
    if request.valuation_date.year > 2023:
        warnings.append("outside_observed_calibration_year")
    if fields.get("unitsres") is not None and fields["unitsres"] != {
        "single_family": 1, "two_family": 2, "three_family": 3,
    }[request.property_type]:
        warnings.append("unit_count_and_property_type_disagree")
    missing = sorted(selected.columns[selected.isna().iloc[0]])
    interval = None
    method = lock["interval_methods"][request.mode]
    if bundle.intervals is not None:
        low, high = (float(value[0]) for value in bounds(points, bundle.intervals[request.mode], method, rules))
        if isfinite(high):
            interval = (low, high)
    anomaly = None
    if request.observed_price_usd is not None:
        anomaly = discrepancy(point, request.observed_price_usd,
                              interval[0] if interval else 0., interval[1] if interval else np.inf,
                              bool(warnings), rules["practical_gap_fraction"], request.observed_price_kind)
    refs = []
    if bundle.comparables is not None and parcel_hash is not None:
        shaped = bundle.prepare(raw, meta, request.mode).iloc[0]
        refs = bundle.comparables.find(shaped, pd.Timestamp(date_text), request.borough,
                                       request.property_type, parcel_hash)
    return Valuation(rules["version"], lock["lock_sha256"], lock["data_manifest_sha256"],
                     lock["limited"] if request.mode == "limited" else lock["predictor"],
                     date_text, "USD", "ft²", request.mode, point, interval, rules["coverage"], method,
                     missing, "review" if warnings else "within_screened_support", warnings,
                     float(points.spread.iloc[0]) if request.mode == "full" else None,
                     anomaly, refs, "matched" if refs else "no_comparable_sales_found",
                     "Historical model association. No independent market appraisal.",
                     "log1p(USD) disagreement", "Scope and support diagnostics")


def what_if(bundle, request, field, values):
    if field not in {"lotarea", "bldgarea", "numfloors", "unitsres"} or not 1 <= len(values) <= 16:
        raise ValueError("Use a bounded sweep over a supported size or unit field")
    results = []
    for value in values:
        fields = {**request.fields, field: value}
        if field == "bldgarea" and fields.get("residential_floor_share") is not None:
            if not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError("Building area must be positive")
            original = request.fields.get("bldgarea")
            residential = original * fields["residential_floor_share"] if original else None
            fields["residential_floor_share"] = residential / value if residential is not None and value >= residential else None
        results.append(predict_price(bundle, replace(request, fields=fields, observed_price_usd=None)))
    return results


def smoke():
    bundle = ServingBundle()
    sample = Request(date(2023, 6, 1), "queens", "single_family",
                     {"lotarea": 2500, "bldgarea": 1400, "numfloors": 2, "unitsres": 1,
                      "yearbuilt": 1955, "latitude": 40.72, "longitude": -73.82})
    value = predict_price(bundle, sample)
    if value.interval_usd is None or not value.interval_usd[0] <= value.estimate_usd <= value.interval_usd[1]:
        raise ValueError("Inference smoke failed interval consistency")
    print(asdict(value))
