"""Typed product adapter shared by the two CasaCast interfaces."""
import csv
import io
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr, ValidationError, field_validator

from src.phase03_clean import digest
from src.phase11_inference import Valuation
from src.phase11_serving import Request, ServingBundle, predict_price, what_if
from src.phase11_training import canonical_digest, read
from src.portability import matches_digest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CLEANED = ROOT / "data/processed/nyc/phase03/verified_v1"
BOROUGHS = {"bronx": "Bronx", "brooklyn": "Brooklyn", "manhattan": "Manhattan",
            "queens": "Queens", "staten_island": "Staten Island"}
TYPES = {"single_family": "Single-family", "two_family": "Two-family", "three_family": "Three-family"}
DERIVED = {"valuation_month", "property_age", "building_area_per_unit", "land_area_per_unit", "building_area_per_floor"}
FIELDS = {"lotarea": "Lot area", "bldgarea": "Building area", "yearbuilt": "Year built",
          "unitsres": "Residential units", "numfloors": "Floors", "latitude": "Latitude",
          "longitude": "Longitude", "lotfront": "Lot frontage", "lotdepth": "Lot depth",
          "bldgfront": "Building frontage", "bldgdepth": "Building depth", "bldgclass": "Building class",
          "zonedist1": "Primary zoning district", "numbldgs": "Buildings on parcel",
          "residential_floor_share": "Residential floor share", "comarea": "Commercial floor area"}
SWEEPS = {"bldgarea": ("Building area", 200, 20000), "lotarea": ("Lot area", 250, 50000),
          "numfloors": ("Floors", 1, 6), "unitsres": ("Residential units", 1, 3)}
# Input limits shown by the form. The locked predictor enforces its own checks.
FIELD_LIMITS = {"latitude": (40.4, 41.0), "longitude": (-74.3, -73.65), "yearbuilt": (1600, None),
                "unitsres": (1, 3), "residential_floor_share": (0, 1)}
WHOLE_NUMBERS = {"yearbuilt", "unitsres", "numbldgs"}
MARKET_YEARS = (2019, 2022)
MARKET_CUTOFFS = (date(2019, 1, 1), date(2024, 12, 31))
BATCH_MAX_ROWS = 100
BATCH_MAX_BYTES = 262144
REPORT_FILES = {
    "benchmark": "final_benchmark.csv", "coverage": "final_interval_coverage.csv",
    "segments": "final_segment_errors.csv", "temporal": "phase12/temporal_comparison.csv",
    "paired": "phase12/paired_comparisons.csv", "anomalies": "final_anomalies.csv",
    "efficiency": "efficiency.csv", "importance": "phase10/importance.csv",
    "definitions": "phase03/canonical_schema.csv",
}
FIGURES = {
    "prices": ("phase12/figures/observed_vs_predicted.png", "Real sale prices compared with estimates"),
    "residuals": ("phase12/figures/quarterly_residuals.png", "Typical difference between estimates and sale prices, by quarter"),
}
CSV_HEAD = ("input_id", "valuation_date", "borough", "property_type", "mode", "source_available_on",
            "bbl", "observed_price_usd", "observed_price_kind", "currency", "area_unit")
CSV_RESULT = ("input_id", "row", "status", "error", "estimate_usd", "lower_usd", "upper_usd", "nominal_level",
              "currency", "area_unit", "valuation_date", "input_mode", "predictor", "run_id", "warnings",
              "missing_features", "discrepancy_status", "observed_price_kind", "gap_usd", "gap_percent")


class ArtifactUnavailable(RuntimeError):
    """A required local artifact failed verification. This is never a caller error."""


class ValuationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valuation_date: date
    borough: Literal["bronx", "brooklyn", "manhattan", "queens", "staten_island"]
    property_type: Literal["single_family", "two_family", "three_family"]
    mode: Literal["limited", "full"] = "limited"
    fields: dict[str, StrictStr | StrictFloat | StrictInt | None] = Field(max_length=60)
    source_available_on: date | None = None
    observed_price_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    observed_price_kind: Literal["sale", "listing"] = "sale"
    bbl: str | None = Field(default=None, pattern=r"^[1-5][0-9]{9}$")
    currency: Literal["USD"] = "USD"
    area_unit: Literal["ft2"] = "ft2"
    run_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @field_validator("fields")
    @classmethod
    def finite_fields(cls, fields):
        # JSON serialization turns NaN and infinity into null, so reject them before caching.
        for key, value in fields.items():
            if isinstance(value, (int, float)):
                try:
                    finite = math.isfinite(value)
                except OverflowError:
                    finite = False
                if not finite:
                    raise ValueError(f"{FIELDS.get(key, key)} must be a finite number")
        return fields


class SweepInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    property: ValuationInput
    field: Literal["lotarea", "bldgarea", "numfloors", "unitsres"]
    values: list[float] = Field(min_length=2, max_length=12)
    compare_modes: bool = False


@dataclass(frozen=True)
class WebValuation(Valuation):
    date_context: Literal["calibration_year", "final_evaluation_year"]


def records(frame):
    return frame.replace([np.inf, -np.inf], np.nan).astype(object).where(frame.notna(), None).where(
        ~frame.isin([np.inf, -np.inf]), None).to_dict(orient="records")


@lru_cache(maxsize=1)
def evidence():
    final = read(REPORTS / "phase12/verification.json")
    receipt = read(REPORTS / "phase12/prediction_lock.json")
    access = read(REPORTS / "phase12/target_access.json")
    if (final["T21"] != "PASS" or access["status"] != "EVALUATED"
            or len({final["predictions_sha256"], receipt["sha256"], access["prediction_sha256"]}) != 1):
        raise ArtifactUnavailable("Final evaluation receipts disagree")
    for path, expected in final["aggregate_artifact_canonical_hashes"].items():
        if canonical_digest(ROOT / path) != expected:
            raise ArtifactUnavailable(f"Research artifact changed: {path}")
    for figure in read(REPORTS / "phase12/figure_manifest.json"):
        if digest(ROOT / figure["path"]) != figure["sha256"]:
            raise ArtifactUnavailable("Research figure changed")
    phase10 = read(REPORTS / "phase10/verification.json")["artifact_hashes"]
    for path in ("reports/efficiency.csv", "reports/phase10/importance.csv"):
        if not matches_digest(ROOT / path, phase10[path]):
            raise ArtifactUnavailable("Earlier research artifact changed")
    return final


@lru_cache(maxsize=16)
def report_table(key):
    evidence()
    return pd.read_csv(REPORTS / REPORT_FILES[key])


@lru_cache(maxsize=1)
def floor_bounds():
    """Development-era floor range. The locked range screen omits this field."""
    summary = pd.read_csv(REPORTS / "phase03/numeric_summary.csv", index_col=0)
    return tuple(float(value) for value in summary.loc["numfloors", ["min", "max"]])


@lru_cache(maxsize=1)
def development_market():
    """Read exactly the four public development roles. Never access held-out stores."""
    sealed = read(REPORTS / "phase03/verification.json")["sha256"]
    result = []
    for year in range(2019, 2023):
        role = "train" if year < 2022 else "validation"
        relative = [f"{role}/{year}_{kind}.parquet" for kind in ("features", "targets")]
        paths = [CLEANED / name for name in relative]
        if any(digest(path) != sealed[name] for name, path in zip(relative, paths, strict=True)):
            raise ArtifactUnavailable("Historical development data changed")
        facts = pd.read_parquet(paths[0], columns=["transaction_id", "bldgarea", "lotarea", "yearbuilt",
                                                   "unitsres", "numfloors", "latitude", "longitude"])
        target = pd.read_parquet(paths[1], columns=["transaction_id", "sale_price"])
        if not facts.transaction_id.equals(target.transaction_id):
            raise ArtifactUnavailable("Historical market IDs are misaligned")
        result.append(facts.assign(price=target.sale_price))
    membership = ROOT / "data/splits/phase04/verified/manifest.parquet"
    expected = read(REPORTS / "phase04/verification.json")["sha256"]["manifest.parquet"]
    if digest(membership) != expected:
        raise ArtifactUnavailable("Market membership changed")
    metadata = pd.read_parquet(membership, columns=[
        "transaction_id", "sale_year", "sale_date", "borough_name", "property_type"],
        filters=[("role", "in", ["train", "validation"])])
    merged = pd.concat(result, ignore_index=True).merge(metadata, on="transaction_id", validate="one_to_one")
    if len(merged) != sum(len(x) for x in result) or not merged.sale_year.between(2019, 2022).all():
        raise ArtifactUnavailable("Historical market scope is invalid")
    return merged


def format_error(exc):
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'row'}: {e['msg']}"
                         for e in exc.errors(include_input=False, include_url=False))
    return str(exc)


class Product:
    def __init__(self):
        self.bundle = ServingBundle()
        self.lock = self.bundle.lock
        checked = evidence()
        if self.lock["lock_sha256"] != read(REPORTS / "phase12/protocol_lock.json")["predictor_lock_sha256"]:
            raise ValueError("Evaluation and serving versions differ")
        if canonical_digest(REPORTS / REPORT_FILES["definitions"]) != self.lock["canonical_schema_sha256"]:
            raise ValueError("Serving feature schema changed")
        if checked["prediction_rows"] != 10373:
            raise ValueError("Unexpected final evaluation membership")
        self.inference_lock = RLock()
        self.options = self.category_options()

    def category_options(self):
        model = next(iter(self.bundle.models.values()))
        categories = {}
        for _, transform, cols in model.preprocessor.transformers_:
            if not hasattr(transform, "steps"):
                continue
            encoders = [obj for _, obj in transform.steps if hasattr(obj, "categories_")]
            if encoders:
                for field, levels in zip(cols, encoders[0].categories_, strict=True):
                    categories[field] = [str(level) for level in levels if str(level) not in {"__MISSING__", "nan"}]
        return categories

    @property
    def input_fields(self):
        return [f for f in self.lock["feature_order"] if f not in DERIVED]

    def request(self, obj):
        if obj.run_id and obj.run_id != self.lock["lock_sha256"]:
            raise ValueError("The requested model version is unavailable")
        if not date(2023, 1, 1) <= obj.valuation_date <= date.fromisoformat(self.bundle.rules["maximum_valuation_date"]):
            raise ValueError(f"Choose a date from 2023-01-01 to {self.bundle.rules['maximum_valuation_date']}.")
        if obj.mode == "full" and set(obj.fields) - set(self.input_fields):
            raise ValueError("One or more details are not supported")
        fields = {}
        for key, value in obj.fields.items():
            if value is None:
                fields[key] = None
                continue
            if isinstance(value, bool):
                raise ValueError(f"{key} must be a number or documented code")
            if key in self.options:
                if str(value) not in self.options[key]:
                    raise ValueError(f"{FIELDS.get(key, key)} has an option we do not recognize. Leave it blank if you are not sure.")
                fields[key] = str(value)
            elif key in self.input_fields:
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{FIELDS.get(key, key)} must be a finite number")
                if key == "residential_floor_share" and not 0 <= value <= 1:
                    raise ValueError("Residential floor share must be between 0 and 1")
                if key not in {"latitude", "longitude"} and value < 0:
                    raise ValueError(f"{FIELDS.get(key, key)} must be nonnegative")
                fields[key] = value
            else:
                raise ValueError(f"Unexpected field: {key}")
        return Request(obj.valuation_date, obj.borough, obj.property_type, fields, obj.mode,
                       observed_price_usd=obj.observed_price_usd, observed_price_kind=obj.observed_price_kind,
                       bbl=obj.bbl, source_available_on=obj.source_available_on)

    def _disclosures(self, response, floors):
        result = asdict(response)
        low, high = floor_bounds()
        if floors is not None and not low <= floors <= high:
            if "range_extrapolation" not in result["warnings"]:
                result["warnings"].append("range_extrapolation")
            result["ood_status"] = "review"
            if result["discrepancy"]:
                result["discrepancy"]["status"] = "review_required"
        result["date_context"] = "final_evaluation_year" if response.valuation_date[:4] == "2024" else "calibration_year"
        return result

    @lru_cache(maxsize=256)
    def _estimate(self, key):
        request = self.request(ValuationInput.model_validate_json(key))
        return self._disclosures(predict_price(self.bundle, request), request.fields.get("numfloors"))

    def predict(self, payload):
        with self.inference_lock:
            return deepcopy(self._estimate(payload.model_dump_json()))

    def sweep(self, payload):
        label, minimum, maximum = SWEEPS[payload.field]
        vals = payload.values
        if (any(not math.isfinite(v) or not minimum <= v <= maximum for v in vals)
                or vals != sorted(set(vals)) or payload.field == "unitsres" and any(v % 1 for v in vals)):
            raise ValueError(f"{label} scenarios must increase within {minimum:,}–{maximum:,}.")
        request = self.request(payload.property)
        requests = [request]
        if payload.compare_modes and request.mode == "full":
            from dataclasses import replace

            limited = set(self.bundle.rules["limited_fields"])
            requests.append(replace(request, mode="limited",
                                    fields={k: v for k, v in request.fields.items() if k in limited}))
        with self.inference_lock:
            if request.valuation_date <= date.fromisoformat(self.lock["training_max_date"]) or request.valuation_date.year > 2024:
                raise ValueError("Choose a supported historical valuation date from 2023 or 2024.")
            series = [{"mode": req.mode, "values": [
            self._disclosures(r, v if payload.field == "numfloors" else req.fields.get("numfloors"))
            for v, r in zip(vals, what_if(self.bundle, req, payload.field, vals), strict=True)]} for req in requests]
        return {"field": payload.field, "inputs": vals, "series": series}

    @lru_cache(maxsize=1)
    def metadata(self):
        schema = report_table("definitions").set_index("feature")
        market = development_market()
        sample = market.loc[market.sale_year.eq(2021) & market.borough_name.eq("queens")
                            & market.property_type.eq("single_family") & market.unitsres.eq(1)]
        fields = self.bundle.rules["limited_fields"]
        typical = {name: float(sample[name].median()) for name in fields if name not in {"latitude", "longitude"}}
        for key in ("yearbuilt", "unitsres"):
            typical[key] = round(typical[key])
        profile = {
            "valuation_date": "2023-10-01", "borough": "queens", "property_type": "single_family",
            "mode": "limited", "fields": typical,
        }
        coverage = report_table("coverage")
        quarters = coverage.loc[coverage.group.eq("quarter"), "segment"]
        reference = self.bundle.comparables.reference
        return {
            "evaluation_year": int(quarters.str[:4].max()), "validation_year": int(market.sale_year.max()),
            "market_years": sorted(int(year) for year in market.sale_year.unique()),
            "market_cutoffs": [day.isoformat() for day in MARKET_CUTOFFS],
            "support": self.bundle.support_policy,
            "comparables": {"last_sale": reference.sale_date.max().date().isoformat(),
                            "boroughs": sorted(reference.borough_name.unique()),
                            "max_age_days": self.bundle.rules["comparable_max_age_days"],
                            "minimum": self.bundle.rules["minimum_comparables"]},
            "run_id": self.lock["lock_sha256"], "version": self.bundle.rules["version"], "currency": "USD",
            "area_unit": "ft2", "coverage_nominal": self.bundle.rules["coverage"], "modes": self.lock["interval_modes"],
            "start": "2023-01-01", "end": self.bundle.rules["maximum_valuation_date"],
            "boroughs": BOROUGHS, "property_types": TYPES, "preset": profile, "preset_rows": len(sample),
            "fields": [{"id": k, "label": FIELDS.get(k, schema.loc[k, "meaning"]), "unit": str(schema.loc[k, "units"]),
                        "description": str(schema.loc[k, "meaning"]), "categories": self.options.get(k),
                        "limited": k in fields, "required": k in {"lotarea", "bldgarea"},
                        "min": FIELD_LIMITS.get(k, (None, None))[0], "max": FIELD_LIMITS.get(k, (None, None))[1],
                        "whole": k in WHOLE_NUMBERS}
                       for k in self.input_fields],
            "sweeps": SWEEPS, "batch_max_rows": BATCH_MAX_ROWS, "batch_max_bytes": BATCH_MAX_BYTES,
            "coverage": records(coverage.loc[coverage.group.eq("overall") |
                                              coverage.segment.isin(
                                                  ["above_2m", "at_or_below_25k", *self.bundle.support_policy["low_support_boroughs"]])]),
        }

    @lru_cache(maxsize=64)
    def market(self, year=None, borough=None, property_type=None, published_by=None):
        if published_by and not MARKET_CUTOFFS[0] <= published_by <= MARKET_CUTOFFS[1]:
            raise ValueError(f"Choose a date from {MARKET_CUTOFFS[0]} to {MARKET_CUTOFFS[1]}.")
        if published_by:
            frame = self.bundle.comparables.reference.copy()
            frame["sale_year"] = frame.sale_date.dt.year
            frame = frame.loc[frame.available_at.lt(pd.Timestamp(published_by))]
            source = (f"NYC deed records (ACRIS) from {frame.borough_name.nunique()} boroughs, published before {published_by}."
                      if len(frame) else f"No NYC deed records (ACRIS) were published before {published_by}.")
        else:
            frame = development_market()
            source = (f"NYC Department of Finance sales, {frame.sale_year.min()}–{frame.sale_year.max()}, "
                      f"from {frame.borough_name.nunique()} boroughs.")
        if year:
            frame = frame.loc[frame.sale_year.eq(year)]
        if property_type:
            frame = frame.loc[frame.property_type.eq(property_type)]
        regions = frame.groupby("borough_name").price.agg(rows="size", median_usd="median").reset_index()
        region = frame.loc[frame.borough_name.eq(borough)] if borough else frame
        trend = (region.assign(period=region.sale_date.dt.to_period("Q").astype(str)).groupby("period")
                 .price.agg(rows="size", median_usd="median").reset_index())
        summary = {"rows": len(region), "median_usd": float(region.price.median()) if len(region) >= 20 else None}
        return {"regions": records(regions[regions.rows.ge(20)]), "trend": records(trend[trend.rows.ge(20)]),
                "summary": summary, "source": source, "minimum_group": 20}

    def batch(self, raw):
        if not raw or len(raw) > BATCH_MAX_BYTES:
            raise ValueError("Upload a UTF-8 CSV under 256 KiB.")
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        names = reader.fieldnames or []
        required = {"input_id", "valuation_date", "borough", "property_type", "bldgarea", "lotarea"}
        if len(set(names)) != len(names) or not required.issubset(names) or set(names) - (set(CSV_HEAD) | set(self.input_fields)):
            raise ValueError("CSV headers are invalid. Download the template for supported columns.")
        rows = []
        for n, item in enumerate(reader, 2):
            if len(rows) >= BATCH_MAX_ROWS:
                raise ValueError(f"Submit no more than {BATCH_MAX_ROWS} rows.")
            rows.append((n, item))
        if not rows:
            raise ValueError("The CSV has no property rows.")
        from collections import Counter

        ids = Counter((row.get("input_id") or "").strip() for _, row in rows)
        out = []
        for n, item in rows:
            identity = (item.get("input_id") or "").strip()[:100]
            result = {"input_id": identity, "row": n, "status": "invalid"}
            try:
                if None in item or any(v is None for v in item.values()):
                    raise ValueError("Row does not match the CSV header.")
                if not identity or len(item["input_id"]) > 100 or ids[identity] > 1:
                    raise ValueError("Provide a unique input_id no longer than 100 characters.")
                entered = {k: v.strip() for k, v in item.items() if v.strip()}
                fields = {k: entered.pop(k) for k in self.input_fields if k in entered}
                fields = {k: v if k in self.options else float(v) for k, v in fields.items()}
                entered.pop("input_id")
                model = self.predict(ValuationInput(fields=fields, **entered))
                interval = model["interval_usd"] or (None, None)
                gap = model["discrepancy"] or {}
                result.update(status="ok", estimate_usd=model["estimate_usd"], lower_usd=interval[0],
                              upper_usd=interval[1], nominal_level=model["nominal_level"], currency="USD",
                              area_unit="ft2", valuation_date=model["valuation_date"], predictor=model["predictor"],
                              input_mode=model["input_mode"], run_id=model["run_id"], warnings=" | ".join(model["warnings"]),
                              missing_features=" | ".join(model["missing_features"]), discrepancy_status=gap.get("status"),
                              observed_price_kind=gap.get("price_kind"), gap_usd=gap.get("gap_usd"),
                              gap_percent=gap.get("gap_percent_of_estimate"))
            except (ValueError, ValidationError) as exc:
                result["error"] = format_error(exc)
            out.append(result)
        return out


def csv_results(rows):
    def sanitize(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=CSV_RESULT)
    writer.writeheader()
    writer.writerows({key: sanitize(value) for key, value in row.items()} for row in rows)
    return stream.getvalue()


def template(product):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=[*CSV_HEAD, *product.input_fields])
    writer.writeheader()
    preset = dict(product.metadata()["preset"])
    fields = preset.pop("fields")
    writer.writerow({"input_id": "illustrative-1", "currency": "USD", "area_unit": "ft2", **preset, **fields})
    return stream.getvalue()


@lru_cache(maxsize=1)
def get_product():
    return Product()
