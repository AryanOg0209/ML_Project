from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from src.phase11_review import alternatives, partitions
from src.phase11_serving import Request, ServingBundle, predict_price, what_if
from src.phase11_inference import predict_price as frozen_predict


def test_q4_targets_cannot_fit_their_own_intervals():
    frame = pd.DataFrame({
        "sale_date": pd.date_range("2023-04-01", periods=8, freq="ME"),
        "point": [800000] * 8, "actual": [900000] * 8, "spread": [.1] * 8,
        "borough_name": ["queens"] * 8,
    })
    cut = pd.Timestamp("2023-10-01")
    rules = {"coverage": .8, "adaptive_floor": .12, "minimum_segment_rows": 300}
    fit, q4 = partitions(frame, cut)
    assert fit.index.intersection(q4.index).empty
    poison = frame.copy()
    poison.loc[q4.index, "actual"] = 999000000
    fitted, later = partitions(poison, cut)
    for (_, original), (_, changed) in zip(alternatives(fit, q4, rules), alternatives(fitted, later, rules), strict=True):
        for a, b in zip(original, changed, strict=True):
            assert list(a) == list(b)
    with pytest.raises(ValueError, match="disjoint"):
        partitions(pd.concat([frame, frame.iloc[[-1]]]), cut)


@pytest.mark.parametrize("mode", ["full", "limited"])
def test_production_warnings_preserve_locked_estimate_and_interval(mode):
    bundle = ServingBundle()
    req = Request(date(2023, 6, 1), "queens", "single_family",
                  {"lotarea": 2500, "bldgarea": 1400, "unitsres": 1, "numfloors": 2,
                   "yearbuilt": 1955, "latitude": 40.72, "longitude": -73.82},
                  mode=mode, source_available_on=date(2023, 1, 1))
    original = frozen_predict(bundle, req)
    assert set(original.warnings) <= set(predict_price(bundle, req).warnings)
    for amount, warning in ((25000, "unsupported_extreme_low_price"),
                            (3000000, "limited_luxury_interval_coverage")):
        flagged = predict_price(bundle, replace(req, observed_price_usd=amount))
        assert flagged.estimate_usd == original.estimate_usd
        assert flagged.interval_usd == original.interval_usd
        assert flagged.discrepancy["status"] == "review_required"
        assert warning in flagged.warnings and flagged.ood_status == "review"
    geographic = predict_price(bundle, replace(req, borough="manhattan"))
    assert "limited_borough_interval_coverage" in geographic.warnings
    assert "marginal" in what_if(bundle, req, "bldgarea", [1500])[0].explanation
