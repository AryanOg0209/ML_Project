import numpy as np
import pandas as pd
import pytest

from src.metrics import valuation_metrics
from src.phase06_history import historical_predictions
from src.phase06_uncertainty import block_metrics, paired_intervals


def test_dollar_metrics_known_errors_and_percent_denominator():
    result = valuation_metrics([100., 200., 300.], [100., 100., 900.])
    assert result["mae"] == pytest.approx(700 / 3)
    assert result["rmse"] == pytest.approx((370000 / 3) ** .5)
    assert result["r2"] == pytest.approx(1 - 370000 / 20000)
    assert result["mape_pct"] == pytest.approx(250 / 3)
    assert result["mdape_pct"] == pytest.approx(50)
    assert result["bias"] == pytest.approx(500 / 3)
    assert result["within_10pct"] == pytest.approx(1 / 3)


def test_exact_and_constant_metrics_and_bounds():
    assert valuation_metrics([50, 50], [50, 50])["rmsle"] == 0
    assert np.isnan(valuation_metrics([50, 50], [50, 50])["r2"])
    assert valuation_metrics([100], [0])["mdape_pct"] == 100
    for actual, prediction in [([0], [1]), ([-1], [0]), ([1], [-1]), ([1], [np.inf]), ([1], [0, 1])]:
        with pytest.raises(ValueError, match="positive"):
            valuation_metrics(actual, prediction)


def test_historical_fallback_excludes_future_same_day_and_property():
    date = pd.Timestamp("2021-03-01")
    common = {"borough_name": "queens", "property_type": "single_family",
              "latitude": 40.7, "longitude": -73.8, "bldgarea": 1000.}
    reference = pd.DataFrame([dict(common, sale_date=date-pd.Timedelta(days=20), price=price,
                                  available_at=date+pd.Timedelta(days=offset), property_hash=group)
                              for price, offset, group in [(100, -1, "other"), (900, -1, "self"),
                                                           (800, 0, "same-day"), (700, 1, "future")]])
    query = pd.DataFrame([dict(common, sale_date=date, property_hash="self")])
    result = historical_predictions(reference, query, 500000., support=2).iloc[0]
    assert result.neighborhood == result.comparables == 100
    assert result.fallback == "thin_prior_global"
    query["sale_date"] = date - pd.Timedelta(days=7)
    assert historical_predictions(reference, query, 500000.).iloc[0].fallback == "fixed_no_history"


def test_bootstrap_recomputes_nonlinear_metrics_on_resamples():
    y = np.array([10., 20., 50.])
    pred = np.array([11., 25., 40.])
    result = block_metrics(y, pred, np.array([0, 0, 1]), np.array([[1, 1], [2, 1]]))
    ids = [0, 1, 0, 1, 2]
    expected = valuation_metrics(y[ids], pred[ids])
    np.testing.assert_allclose(result[1], [expected[key] for key in ("rmsle", "rmse", "mae", "r2")])


def test_paired_bootstrap_seed_and_zero_difference():
    rows = pd.DataFrame({"transaction_id": [1, 2, 1, 2], "partition": "oof",
                         "model": ["a", "a", "b", "b"], "actual": [5., 9., 5., 9.],
                         "predicted": [5., 9., 5., 9.],
                         "sale_date": pd.to_datetime(["2021-01-01", "2021-01-10"] * 2)})
    metrics = paired_intervals(rows, repetitions=20, seed=42)
    pd.testing.assert_frame_equal(metrics, paired_intervals(rows, repetitions=20, seed=42))
    np.testing.assert_allclose(metrics[["difference","ci_lower","ci_upper"]], 0.)

def test_inverse_guard_uses_training_price_support():
    from src.phase06_inverse_guard import guard_prediction

    np.testing.assert_array_equal(guard_prediction([100., 500., 9000.], [100., 500.]),
                                  [100., 500., 500.])
