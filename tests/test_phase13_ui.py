import csv
import io
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.streamlit_app import evaluate as analyst_predict
from src.phase11_serving import predict_price as direct_predict
from webapp.nyc_service import ValuationInput, get_product
from webapp.server import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def payload():
    return {"valuation_date": "2023-05-01", "borough": "queens", "property_type": "single_family",
            "fields": {"lotarea": 3000, "bldgarea": 1350, "unitsres": 1, "numfloors": 2,
                       "yearbuilt": 1935, "latitude": 40.72, "longitude": -73.82}}


@pytest.mark.parametrize("mode", ["limited", "full"])
def test_t22_python_api_streamlit_batch_parity(client, payload, mode):
    value = dict(payload, mode=mode)
    if mode == "full":
        value["source_available_on"] = "2023-02-01"
    product = get_product()
    verified = direct_predict(product.bundle, product.request(ValuationInput(**value)))
    response = client.post("/api/predict", json=value)
    assert response.status_code == 200, response.json()
    api = response.json()
    assert api["estimate_usd"] == pytest.approx(verified.estimate_usd, abs=1e-6)
    assert api["interval_usd"] == pytest.approx(verified.interval_usd)
    assert analyst_predict(value)["estimate_usd"] == pytest.approx(api["estimate_usd"])
    raw = io.StringIO()
    row = {"input_id": "unit-test", **{k: v for k, v in value.items() if k != "fields"}, **value["fields"]}
    writer = csv.DictWriter(raw, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
    batch = client.post("/api/batch", files={"file": ("homes.csv", raw.getvalue(), "text/csv")})
    assert batch.status_code == 200, batch.json()
    item = batch.json()["rows"][0]
    assert item["estimate_usd"] == pytest.approx(api["estimate_usd"], abs=1e-6)
    assert [item["lower_usd"], item["upper_usd"]] == pytest.approx(api["interval_usd"])
    assert item["run_id"] == api["run_id"]


def test_t22_streamlit_renders_and_submits(client, payload):
    script = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"
    analyst = AppTest.from_file(str(script), default_timeout=20).run()
    assert not analyst.exception
    assert [tab.label for tab in analyst.tabs] == ["Valuation", "Market", "Research", "What-if", "Batch"]
    analyst.date_input[0].set_value(date(2023, 5, 1))
    for widget in analyst.number_input:
        value = {"Building area (ft²)": 1350, "Lot area (ft²)": 3000,
                 "Year built": 1935, "Residential units": 1, "Floors": 2,
                 "Latitude": 40.72, "Longitude": -73.82}.get(widget.label)
        if value is not None:
            widget.set_value(value)
    next(button for button in analyst.button if button.label == "Estimate value").click().run()
    assert not analyst.exception
    result = client.post("/api/predict", json=payload).json()
    assert analyst.metric[0].value == f"${result['estimate_usd']:,.0f}"


def test_t22_real_routes_artifacts_and_geographical_filters(client, monkeypatch):
    import pandas as pd
    from webapp import nyc_service

    delegate = pd.read_parquet
    product = get_product()
    nyc_service.development_market.cache_clear()
    product.market.cache_clear()

    def guarded(path, *args, **kwargs):
        value = str(path).replace("\\", "/").lower()
        assert not any(token in value for token in (
            "restricted/", "evaluated_rows.parquet", "final_predictions.parquet",
            "final/2024_features", "calibration/2023_targets",
        ))
        return delegate(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded)
    assert client.get("/health").json()["verified_schema"]
    assert client.get("/").status_code == 200
    assert "Property valuation" in client.get("/").text
    assert client.get("/api/meta").json()["preset_rows"] > 100
    recent = client.get("/api/market", params={"year": 2022, "borough": "queens", "property_type": "single_family"}).json()
    prior = client.get("/api/market", params={"published_by": "2021-02-01"}).json()
    assert recent["summary"]["rows"] > 100
    assert recent["trend"] and all(x["period"].startswith("2022") for x in recent["trend"])
    assert any(x["borough_name"] == "staten_island" for x in recent["regions"])
    assert all(x["borough_name"] != "staten_island" for x in prior["regions"])
    assert client.get("/api/market", params={"borough": "ames"}).status_code == 422
    assert len(client.get("/api/benchmark").json()["rows"]) == 19
    assert len(client.get("/api/benchmark?view=development").json()["rows"]) == 19
    assert len(client.get("/api/benchmark?segment=manhattan").json()["rows"]) == 19
    assert client.get("/api/benchmark?segment=unknown").status_code == 404
    insights = client.get("/api/insights").json()
    assert insights["importance"] and insights["efficiency"] and insights["coverage"]
    assert all(client.get(item["url"]).headers["content-type"] == "image/png" for item in insights["figures"])
    assert client.get("/api/figures/unknown").status_code == 422
    assert client.get("/api/review.csv").headers["content-type"].startswith("text/csv")
    assert len(client.get("/boroughs.geojson").json()["features"]) == 5


def test_t22_invalid_units_scope_versions_and_unknown_fields(client, payload):
    for override in [
        {"valuation_date": "2026-01-01"}, {"borough": "ames"}, {"currency": "EUR"}, {"area_unit": "m2"},
        {"run_id": "f" * 64}, {"mode": "full"}, {"bbl": "1001230001"}, {"observed_price_usd": 0},
    ]:
        assert client.post("/api/predict", json=payload | override).status_code == 422, override
    for patch in [{"lotarea": -1}, {"bldgarea": 0}, {"yearbuilt": 2024}, {"unitsres": True},
                  {"latitude": 30}, {"longitude": -1}, {"sale_price": 500000}]:
        assert client.post("/api/predict", json=payload | {"fields": payload["fields"] | patch}).status_code == 422, patch
    assert client.post("/api/predict", json=payload | {
        "mode": "full", "source_available_on": "2023-01-01",
        "fields": payload["fields"] | {"bldgclass": "ZZ"}
    }).status_code == 422


def test_t22_date_context_observed_flags_and_comparables(client, payload):
    original = client.post("/api/predict", json=payload).json()
    assert original["comparable_status"] == "no_comparable_sales_found"
    missing = deepcopy(payload)
    for key in ("latitude", "longitude", "yearbuilt"):
        missing["fields"].pop(key)
    response = client.post("/api/predict", json=missing)
    assert response.status_code == 200
    assert "missing_location" in response.json()["warnings"]
    historical = client.post("/api/predict", json=payload | {"valuation_date": "2024-10-01"}).json()
    assert historical["date_context"] == "final_evaluation_year"
    assert "outside_observed_calibration_year" in historical["warnings"]
    for amount, code in ((25000,"unsupported_extreme_low_price"), (3900000,"limited_luxury_interval_coverage")):
        observed = client.post("/api/predict", json=payload | {"observed_price_usd": amount}).json()
        assert observed["estimate_usd"] == original["estimate_usd"]
        assert observed["interval_usd"] == original["interval_usd"]
        assert code in observed["warnings"] and observed["discrepancy"]["status"] == "review_required"
    with_comps = client.post("/api/predict", json=payload | {"bbl": "4001230001"}).json()
    assert with_comps["comparable_sales"]
    assert all(row["observable_date"] < "2023-05-01" and row["sale_date"] < row["observable_date"]
               for row in with_comps["comparable_sales"])


def test_t22_whatif_recomputes_and_concurrent_results_match(client, payload):
    values = [1000, 1350, 1700]
    response = client.post("/api/whatif", json={"property": payload, "field": "bldgarea", "values": values})
    assert response.status_code == 200, response.json()
    runs = response.json()["series"][0]["values"]
    jobs = [payload | {"fields": payload["fields"] | {"bldgarea": value}} for value in values]
    with ThreadPoolExecutor(3) as pool:
        real = list(pool.map(lambda job: client.post("/api/predict", json=job).json(), jobs))
    assert [row["estimate_usd"] for row in runs] == pytest.approx([row["estimate_usd"] for row in real])
    assert client.post("/api/whatif", json={"property": payload, "field": "bldgarea",
                                            "values": [0, 1700]}).status_code == 422


def test_t22_batch_input_errors_and_export_sanitization(client):
    template = client.get("/api/template.csv")
    assert template.status_code == 200
    assert client.post("/api/batch", files={"file": ("empty.csv", b"", "text/csv")}).status_code == 422
    assert client.post("/api/batch", files={"file": ("oversize.csv", b"x" * 300000, "text/csv")}).status_code == 413
    assert client.post("/api/batch", content=iter([b"x" * 60000] * 5)).status_code == 413
    assert client.post("/api/batch", files={"file": ("../escaped.csv", template.content, "text/csv")}).status_code == 422
    assert client.post("/api/batch", files={"file": ("v.csv", "name,zipcode\nx,y", "text/csv")}).status_code == 422
    csv_body = "input_id,valuation_date,borough,property_type,bldgarea,lotarea\n"
    csv_body += "=1+2,2023-05-01,queens,single_family,1500,2000\n"
    csv_body += "bad,2023-05-01,queens,single_family,-10,2000\n"
    csv_body += "dupe,2023-05-01,queens,single_family,1500,2000\n" * 2
    result = client.post("/api/batch", files={"file": ("mixed.csv", csv_body, "text/csv")}).json()
    assert result["successful"] == 1
    assert [row["status"] for row in result["rows"]] == ["ok", "invalid", "invalid", "invalid"]
    assert result["csv"].splitlines()[1].startswith("'=1+2,")
    assert client.post("/api/batch?output=csv", files={"file": ("mixed.csv", csv_body, "text/csv")}).headers[
        "content-type"].startswith("text/csv")


def test_t22_missing_model_fails_closed(client, monkeypatch):
    def missing():
        raise FileNotFoundError("private local artifact path")

    monkeypatch.setattr("webapp.server.get_product", missing)
    out = client.get("/health")
    assert out.status_code == 503
    assert "private" not in out.text
