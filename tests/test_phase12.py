import pandas as pd
import pytest

from src.phase03_clean import policy_digest
from src.phase12_evaluation import evaluate_final, exclusive_json, validate_predictions
from src.phase12_reporting import independent_metrics
from src.metrics import valuation_metrics


def fixture():
    frame = pd.DataFrame({"sale_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                          "locked_ensemble": [101., 140.]},
                         index=pd.Index(["x", "y"], name="transaction_id"))
    protocol = {"rules": {"models": ["locked_ensemble"], "rows": 2, "year": 2024},
                "final_ids_sha256": policy_digest(frame.index.tolist())}
    return frame, protocol


def test_t21_reject_labels_and_reordered_prediction_ids():
    frame, protocol = fixture()
    validate_predictions(frame, protocol)
    for unauthorized in (frame.iloc[::-1], frame.assign(actual=[120, 145]),
                         frame.assign(locked_ensemble=[-1, 2])):
        with pytest.raises(ValueError, match="immutable"):
            validate_predictions(unauthorized, protocol)


def test_t21_preflight_blocks_target_load_on_prediction_failure(monkeypatch):
    def reject(_):
        raise ValueError("Prediction checksum mismatch")

    def target_read(*_):
        pytest.fail("Target store must stay untouched on a bad prediction checksum")

    monkeypatch.setattr("src.phase12_evaluation.verify_protocol", lambda: ({}, None))
    monkeypatch.setattr("src.phase12_evaluation.verified_predictions", reject)
    monkeypatch.setattr("src.phase12_evaluation.open_targets", target_read)
    with pytest.raises(ValueError, match="checksum"):
        evaluate_final()


def test_t21_completed_run_cannot_read_targets_twice(tmp_path, monkeypatch):
    access = tmp_path / "receipt.json"
    exclusive_json(access, {"status": "EVALUATED"})
    with pytest.raises(FileExistsError):
        exclusive_json(access, {"status": "OPENED"})
    monkeypatch.setattr("src.phase12_evaluation.ACCESS", access)
    monkeypatch.setattr("src.phase12_evaluation.verify_protocol", lambda: ({}, None))
    monkeypatch.setattr("src.phase12_evaluation.verified_predictions", lambda _: (None, None))
    monkeypatch.setattr("src.phase12_evaluation.open_targets", lambda *_: pytest.fail("Second read"))
    with pytest.raises(PermissionError, match="complete"):
        evaluate_final()


def test_t21_independent_metric_reconciliation_detects_modified_summary():
    frame, _ = fixture()
    frame["actual"] = [120., 145.]
    model = "locked_ensemble"
    table = pd.DataFrame([{"model": model, **valuation_metrics(frame.actual, frame[model])}])
    independent_metrics(frame, table)
    with pytest.raises(AssertionError):
        independent_metrics(frame, table.assign(rmsle=0.))
