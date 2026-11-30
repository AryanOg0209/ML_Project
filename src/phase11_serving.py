"""Phase 11 support disclosures around the unchanged valuation pipeline."""
from dataclasses import asdict, replace
from pathlib import Path

from src.phase11_inference import (
    Request, ServingBundle as FrozenBundle, predict_price as frozen_predict, what_if as frozen_what_if,
)
from src.phase11_training import MODELS, REPORTS, canonical_digest, read

POLICY = Path("configs/phase11_support.json")


class ServingBundle(FrozenBundle):
    def __init__(self):
        super().__init__()
        binding = read(REPORTS / "support_binding.json")
        if (binding["predictor_lock_sha256"] != self.lock["lock_sha256"]
                or binding["parameters_sha256"] != canonical_digest(MODELS / "interval_parameters.json")
                or binding["policy_sha256"] != canonical_digest(POLICY)
                or binding["source_sha256"] != canonical_digest(__file__)):
            raise ValueError("Coverage support policy does not match the locked bundle")
        self.support_policy = read(POLICY)


def disclose(result, request, policy):
    warnings = list(result.warnings)
    guidance = []
    upper = result.interval_usd[1] if result.interval_usd else result.estimate_usd
    observed = request.observed_price_usd
    if upper > policy["luxury_price"] or (observed is not None and observed > policy["luxury_price"]):
        warnings.append("limited_luxury_interval_coverage")
        guidance.append("Luxury sale coverage was below the nominal level in the 2023 forward check.")
    if (result.estimate_usd <= policy["low_price"]
            or (observed is not None and observed <= policy["low_price"])):
        warnings.append("unsupported_extreme_low_price")
        guidance.append("The forward sample contained nine extreme low-price sales. Their terms and conditional coverage are unverified.")
    if request.borough in policy["low_support_boroughs"]:
        warnings.append("limited_borough_interval_coverage")
        guidance.append("The borough had weak interval coverage in the 2023 forward check.")
    discrepancy = result.discrepancy
    if discrepancy and guidance:
        discrepancy = {**discrepancy, "status": "review_required"}
    return replace(result, warnings=warnings, discrepancy=discrepancy,
                   ood_status="review" if warnings else result.ood_status,
                   explanation=" ".join([result.explanation,
                                         "The nominal level describes marginal calibration. Conditional or future coverage can differ.",
                                         *guidance]))


def predict_price(bundle, request):
    return disclose(frozen_predict(bundle, request), request, bundle.support_policy)


def what_if(bundle, request, field, values):
    results = frozen_what_if(bundle, request, field, values)
    context = replace(request, observed_price_usd=None)
    return [disclose(result, context, bundle.support_policy) for result in results]


def smoke():
    from datetime import date

    bundle = ServingBundle()
    request = Request(date(2023, 6, 1), "queens", "single_family",
                      {"lotarea": 2500, "bldgarea": 1400, "unitsres": 1, "numfloors": 2,
                       "yearbuilt": 1955, "latitude": 40.72, "longitude": -73.82},
                      observed_price_usd=25000)
    result = predict_price(bundle, request)
    if (result.interval_usd is None or not result.interval_usd[0] <= result.estimate_usd <= result.interval_usd[1]
            or result.discrepancy["status"] != "review_required"):
        raise ValueError("Serving smoke failed interval or warning consistency")
    print(asdict(result))
