"""Phase 13B regressions. Real locked models; no external data or 2024 outcomes are read."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.phase03_clean import digest
from src.phase10_robustness import OODDetector
from src.phase11_inference import ServingBundle as FrozenBundle
from src.phase11_serving import POLICY, predict_price
from src.phase11_training import LOCK, MODELS, canonical_digest, read
from webapp import nyc_service, server
from webapp.nyc_service import Product, ValuationInput

ROOT = Path(__file__).resolve().parents[1]
CASE = {"valuation_date": "2023-05-01", "borough": "queens", "property_type": "single_family",
        "fields": {"lotarea": 3000, "bldgarea": 1350, "unitsres": 1, "numfloors": 2,
                   "yearbuilt": 1935, "latitude": 40.72, "longitude": -73.82}}


@lru_cache(maxsize=1)
def offline_product():
    """Adapter over checksum-verified models, without the external comparable reference.

    Test-only: production startup must keep failing closed when that file is absent.
    """
    lock = read(LOCK)
    for name, expected in lock["artifacts"].items():
        if name == lock["comparable_reference"]["path"]:
            continue
        actual = canonical_digest(name) if name.endswith(".json") else digest(Path(name))
        assert actual == expected, name
    bundle = object.__new__(FrozenBundle)
    bundle.lock, bundle.rules = lock, lock["rules"]
    bundle.policy = read(MODELS / "fitted_policy.json")
    bundle.models = {name: joblib.load(MODELS / f"{lock['variant']}_{name}.joblib")
                     for name in lock["constituents"]}
    bundle.limited = joblib.load(MODELS / "limited_gbm.joblib")
    bundle.detector = OODDetector(**bundle.policy["ood"])
    bundle.comparables = None
    bundle.intervals = read(MODELS / "interval_parameters.json")
    bundle.support_policy = read(POLICY)
    product = object.__new__(Product)
    product.bundle, product.lock = bundle, lock
    product.inference_lock = nyc_service.RLock()
    product.options = product.category_options()
    return product


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "get_product", offline_product)
    return TestClient(server.app, raise_server_exceptions=False)


def post_raw(client, text):
    return client.post("/api/predict", content=text, headers={"content-type": "application/json"})


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999", "1" + "0" * 400])
def test_non_finite_or_overflowing_json_is_rejected(client, literal):
    body = json.dumps(CASE).replace('"yearbuilt": 1935', f'"yearbuilt": {literal}')
    assert post_raw(client, body).status_code == 422


@pytest.mark.parametrize("literal", ["nan", "inf", "-inf", "1e999"])
def test_non_finite_batch_value_is_invalid_not_missing(client, literal):
    text = ("input_id,valuation_date,borough,property_type,bldgarea,lotarea,yearbuilt\n"
            f"a,2023-05-01,queens,single_family,1350,3000,{literal}\n"
            "b,2023-05-01,queens,single_family,1350,3000,\n")
    rows = client.post("/api/batch", files={"file": ("x.csv", text, "text/csv")}).json()["rows"]
    assert [row["status"] for row in rows] == ["invalid", "ok"]


def test_cached_result_cannot_be_changed_by_a_caller():
    payload = ValuationInput(**CASE)
    first = offline_product().predict(payload)
    expected = first["estimate_usd"]
    first["warnings"].append("tampered")
    first["estimate_usd"] = -1
    second = offline_product().predict(payload)
    assert second["estimate_usd"] == expected
    assert "tampered" not in second["warnings"]


@pytest.mark.parametrize("mode", ["limited", "full"])
def test_implausible_floor_count_gets_a_warning_without_changing_the_estimate(mode):
    product = offline_product()
    value = CASE | {"mode": mode, "fields": CASE["fields"] | {"numfloors": 1_000_000},
                    "observed_price_usd": 500_000}
    if mode == "full":
        value["source_available_on"] = "2023-02-01"
    payload = ValuationInput(**value)
    result = product.predict(payload)
    direct = predict_price(product.bundle, product.request(payload))
    assert result["estimate_usd"] == pytest.approx(direct.estimate_usd, rel=1e-12)
    assert "range_extrapolation" in result["warnings"]
    assert result["ood_status"] == "review"
    assert result["discrepancy"]["status"] == "review_required"


def test_ordinary_property_has_no_new_floor_warning():
    assert "range_extrapolation" not in offline_product().predict(ValuationInput(**CASE))["warnings"]


def test_observed_price_never_changes_estimate_or_interval():
    product = offline_product()
    base = product.predict(ValuationInput(**CASE))
    for amount in (25_000, 900_000, 3_900_000):
        priced = product.predict(ValuationInput(**CASE, observed_price_usd=amount))
        assert priced["estimate_usd"] == base["estimate_usd"]
        assert priced["interval_usd"] == base["interval_usd"]
        assert priced["discrepancy"]["gap_usd"] == pytest.approx(amount - base["estimate_usd"])


def test_locked_models_reproduce_recorded_phase13_responses():
    examples = read(ROOT / "reports/phase13/http_examples.json")["examples"]
    checked = 0
    for example in examples:
        response = example.get("response", {})
        if "estimate_usd" not in response:
            continue
        actual = offline_product().predict(ValuationInput(**example["request"]))
        assert actual["estimate_usd"] == pytest.approx(response["estimate_usd"], rel=1e-9)
        assert actual["interval_usd"] == pytest.approx(response["interval_usd"], rel=1e-9)
        checked += 1
    assert checked >= 2


def test_api_batch_and_direct_predictions_match(client):
    product = offline_product()
    direct = predict_price(product.bundle, product.request(ValuationInput(**CASE)))
    api = client.post("/api/predict", json=CASE).json()
    head = [key for key in CASE if key != "fields"]
    text = (",".join(["input_id", *head, *CASE["fields"]]) + "\n"
            + ",".join(["a", *(CASE[key] for key in head), *map(str, CASE["fields"].values())]) + "\n")
    row = client.post("/api/batch", files={"file": ("x.csv", text, "text/csv")}).json()["rows"][0]
    assert api["estimate_usd"] == pytest.approx(direct.estimate_usd, abs=1e-6)
    assert row["estimate_usd"] == pytest.approx(direct.estimate_usd, abs=1e-6)
    assert [row["lower_usd"], row["upper_usd"]] == pytest.approx(api["interval_usd"])


def test_research_evidence_verifies_after_git_line_ending_conversion(client):
    nyc_service.evidence.cache_clear()
    nyc_service.report_table.cache_clear()
    for route in ("/api/benchmark", "/api/insights", "/api/figures/prices", "/api/review.csv"):
        assert client.get(route).status_code == 200, route


def test_text_receipt_accepts_only_line_ending_changes(tmp_path):
    from hashlib import sha256

    from src.portability import matches_digest

    expected = sha256(b"a,b\r\n1,2\r\n").hexdigest()
    path = tmp_path / "table.csv"
    for content, valid in ((b"a,b\r\n1,2\r\n", True), (b"a,b\n1,2\n", True), (b"a,b\n1,3\n", False)):
        path.write_bytes(content)
        assert matches_digest(path, expected) is valid
    binary = tmp_path / "model.joblib"
    binary.write_bytes(b"a,b\n1,2\n")
    assert not matches_digest(binary, expected)


@pytest.mark.parametrize("route", ["/api/benchmark", "/api/insights", "/api/review.csv"])
def test_failed_evidence_check_returns_503_without_details(client, monkeypatch, route):
    nyc_service.evidence.cache_clear()
    nyc_service.report_table.cache_clear()
    monkeypatch.setattr(nyc_service, "matches_digest", lambda *_: False, raising=False)
    monkeypatch.setattr(nyc_service, "digest", lambda *_: "private-path", raising=False)
    response = client.get(route)
    nyc_service.evidence.cache_clear()
    nyc_service.report_table.cache_clear()
    assert response.status_code == 503
    assert "private" not in response.text


@pytest.mark.parametrize("route", ["/api/market", "/api/meta"])
def test_missing_market_data_returns_503(client, monkeypatch, tmp_path, route):
    nyc_service.development_market.cache_clear()
    product = offline_product()
    product.market.cache_clear()
    product.metadata.cache_clear()
    monkeypatch.setattr(nyc_service, "CLEANED", tmp_path / "private-data")
    response = client.get(route)
    assert response.status_code == 503
    assert "private-data" not in response.text


def test_production_bundle_still_requires_comparable_reference(monkeypatch):
    from src import phase11_inference

    real = phase11_inference.digest
    reference = Path(read(LOCK)["comparable_reference"]["path"])

    def absent(path):
        if Path(path) == reference:
            raise FileNotFoundError(path)
        return real(path)

    monkeypatch.setattr(phase11_inference, "digest", absent)
    with pytest.raises(FileNotFoundError):
        phase11_inference.verify_lock()


def test_whatif_floor_warning_follows_base_property(client):
    for floors, warned in ((2, False), (1_000_000, True)):
        property_ = CASE | {"fields": CASE["fields"] | {"numfloors": floors}}
        response = client.post("/api/whatif", json={"property": property_, "field": "bldgarea",
                                                    "values": [1200, 1350]})
        assert response.status_code == 200, response.text
        for result in response.json()["series"][0]["values"]:
            assert ("range_extrapolation" in result["warnings"]) is warned


def test_streamlit_handles_failed_artifact_check(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def unavailable():
        raise nyc_service.ArtifactUnavailable("private artifact detail")

    monkeypatch.setattr(nyc_service, "get_product", unavailable)
    page = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=20).run()
    assert not page.exception
    assert page.error
    assert all("private" not in item.value for item in page.error)


def test_saved_ensemble_opens_windows_model_paths_and_still_checks_hashes(monkeypatch):
    from types import SimpleNamespace

    from src import phase08_ensemble

    registry = read(ROOT / "reports/phase07/model_registry.json")["candidate_models"]["ridge"]
    windows_path = registry["path"].replace("/", "\\")
    spec = SimpleNamespace(constituents=("ridge",), kind="blend", model_paths={"ridge": windows_path},
                           model_sha256s={"ridge": registry["sha256"]}, gate_feature="",
                           predict_from_base=lambda base, **_: base["ridge"].to_numpy())
    monkeypatch.setattr(phase08_ensemble.joblib, "load",
                        lambda _: SimpleNamespace(predict=lambda frame: [1.0] * len(frame)))
    frame = pd.DataFrame({"x": [1, 2]})
    assert list(phase08_ensemble.EnsembleSpec.predict_raw(spec, frame)) == [1.0, 1.0]
    spec.model_sha256s["ridge"] = "0" * 64
    with pytest.raises(RuntimeError, match="SHA mismatch"):
        phase08_ensemble.EnsembleSpec.predict_raw(spec, frame)


def test_source_download_uses_a_curl_command_that_exists_on_this_platform(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from src import acquire

    commands = []

    def fake_run(command, **_):
        commands.append(command)
        Path(command[command.index("-o") + 1]).write_bytes(b"data")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(acquire, "ROOT", tmp_path)
    monkeypatch.setattr(acquire.subprocess, "run", fake_run)
    for platform, executable in (("darwin", "curl"), ("linux", "curl"), ("win32", "curl.exe")):
        monkeypatch.setattr("sys.platform", platform)
        destination = tmp_path / "raw" / f"{platform}.csv"
        result = acquire.download_file("https://example.invalid/x", destination, use_curl=True)
        assert commands[-1][0] == executable
        assert result["file_path"] == f"raw/{platform}.csv"


def test_phase07_verifier_reads_windows_registry_paths(monkeypatch):
    """Stops at the first absent prediction cache, after every candidate model is checked."""
    from src import phase07_verify

    class Reached(Exception):
        pass

    loaded = []
    real_load = joblib.load
    monkeypatch.setattr(phase07_verify, "tuned_trials", lambda: (None, None))
    monkeypatch.setattr(phase07_verify.joblib, "load", lambda path: loaded.append(path) or real_load(path))

    def stop_at_cache(path):
        if Path(path).name == "oof.parquet":
            assert "\\" not in str(path)
            raise Reached
        return digest(path)

    monkeypatch.setattr(phase07_verify, "digest", stop_at_cache)
    with pytest.raises(Reached):
        phase07_verify.run()
    assert len(loaded) == 9


def test_browser_icon_request_is_not_an_error(client):
    response = client.get("/favicon.ico")
    assert response.status_code == 204
    assert response.content == b""
