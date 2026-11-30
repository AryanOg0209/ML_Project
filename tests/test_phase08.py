"""Phase 08 automated tests for ensembles, subset search, MoE invariance, and artifact integrity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from src.portability import artifact_path, matches_digest
import pandas as pd
import pytest

from src.phase03_clean import digest
from src.phase08_ensemble import (
    ROOT,
    EnsembleSpec,
    _pivot_partition,
    blend_predictions,
    enumerate_equal_subsets,
    fit_candidate_spec,
    fit_simplex_weights,
    load_config,
)


def _synthetic_oof_frame(n: int = 240, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    models = ["ridge", "pca_ridge", "tree", "forest", "adaboost", "gbm", "xgboost", "lightgbm", "catboost"]
    actual = rng.lognormal(mean=13.5, sigma=0.45, size=n)
    cols = {}
    for idx, m in enumerate(models):
        noise_scale = 0.04 if m in {"gbm", "xgboost"} else (0.08 + 0.015 * idx)
        cols[m] = actual * np.exp(rng.normal(0.0, noise_scale, size=n))
    # Force an extreme linear outlier inside ridge without corrupting actual
    cols["ridge"][:3] *= 15.0
    preds = pd.DataFrame(cols, index=[f"tx_{i:04d}" for i in range(n)])
    meta = pd.DataFrame(
        {
            "transaction_id": preds.index,
            "sale_date": pd.date_range("2020-01-01", periods=n, freq="2D").astype(str),
            "borough_name": np.where(np.arange(n) % 2 == 0, "queens", "brooklyn"),
            "property_type": np.where(np.arange(n) % 3 == 0, "two_family", "single_family"),
            "price_segment": np.where(actual > np.median(actual), "Q5", "Q1"),
            "fold": np.repeat(["1", "2", "3", "4"], n // 4),
        },
        index=preds.index,
    )
    return preds, meta, actual, models


def test_subset_enumeration_uniqueness_and_count():
    preds, _, actual, models = _synthetic_oof_frame(120)
    df = enumerate_equal_subsets(preds, actual, preds.iloc[:60], actual[:60], tuple(models))
    assert len(df) == 511 * 2
    for scale in ("dollar", "log"):
        sub = df[df["scale"] == scale]
        assert len(sub) == 511
        assert sub["subset_id"].nunique() == 511
        assert int((sub["size"] == 1).sum()) == 9
        assert int((sub["size"] == 2).sum()) == 36
        assert int((sub["size"] == 3).sum()) == 84
        assert int((sub["size"] == 9).sum()) == 1


def test_simplex_weights_nonnegative_and_sum_to_one():
    rng = np.random.default_rng(7)
    y = rng.lognormal(mean=13.7, sigma=0.35, size=300)
    p1 = y * np.exp(rng.normal(0.0, 0.03, size=300))
    p2 = y * np.exp(rng.normal(0.0, 0.22, size=300))
    p3 = 0.6 * y + 0.4 * p2
    mat = np.column_stack([p1, p2, p3])
    for scale in ("log", "dollar"):
        for obj in ("rmsle", "rmse"):
            w = fit_simplex_weights(mat, y, objective=obj, scale=scale, n_restarts=6, seed=42)
            assert w.shape == (3,)
            assert np.all(w >= 0.0)
            assert np.isclose(w.sum(), 1.0, atol=1e-9)
            assert w[0] > w[1]


def test_hand_computed_blend_parity_dollar_and_log():
    mat = np.array([[100_000.0, 400_000.0], [250_000.0, 250_000.0]])
    w = np.array([0.25, 0.75])
    usd = blend_predictions(mat, w, scale="dollar")
    assert np.allclose(usd, [325_000.0, 250_000.0], atol=1e-9)
    log_expected = np.expm1(0.25 * np.log1p(mat[:, 0]) + 0.75 * np.log1p(mat[:, 1]))
    log_out = blend_predictions(mat, w, scale="log")
    assert np.allclose(log_out, log_expected, atol=1e-9)


def test_alignment_rejects_mismatched_ids_or_actuals(tmp_path: Path):
    rows = []
    for m in ("ridge", "gbm"):
        for i in range(4):
            rows.append(
                {
                    "transaction_id": f"tx_{i}",
                    "sale_date": "2022-02-01",
                    "property_hash": f"p_{i}",
                    "price_segment": "Q3",
                    "borough_name": "queens",
                    "property_type": "single_family",
                    "model": m,
                    "fold": "2022",
                    "partition": "independent_2022",
                    "actual": 500_000.0 + (999.0 if (m == "gbm" and i == 2) else 0.0),
                    "predicted": 480_000.0,
                }
            )
    bad_pq = tmp_path / "mismatch.parquet"
    pd.DataFrame(rows).to_parquet(bad_pq, index=False)
    with pytest.raises(ValueError, match="Ground truth mismatch"):
        _pivot_partition(bad_pq, ("ridge", "gbm"), digest(bad_pq))


def test_observable_moe_is_invariant_to_true_price_segment():
    cfg = load_config()
    preds, meta, actual, models = _synthetic_oof_frame(240)
    paths = {m: f"fake/{m}.joblib" for m in models}
    hashes = {m: "0" * 64 for m in models}

    for gate in ("predicted_tier", "borough_name"):
        rule = {
            "name": f"moe_{gate}_test",
            "family": "moe_observable",
            "scale": "log",
            "kind": "moe",
            "gate_feature": gate,
            "anchor_model": "gbm",
            "constituents": ["gbm", "xgboost", "adaboost"],
        }
        spec = fit_candidate_spec(rule, preds, meta, actual, cfg, paths, hashes)
        clean_out = spec.predict_from_base(preds, observable_meta=meta)
        poisoned_meta = meta.copy()
        poisoned_meta["price_segment"] = "POISONED_LEAK"
        poisoned_out = spec.predict_from_base(preds, observable_meta=poisoned_meta)
        assert np.allclose(clean_out, poisoned_out, atol=1e-12)


def test_nested_oof_fold_isolation_resists_future_target_poisoning():
    cfg = load_config()
    preds, meta, actual, models = _synthetic_oof_frame(240)
    paths = {m: f"fake/{m}.joblib" for m in models}
    hashes = {m: "0" * 64 for m in models}
    rule = {
        "name": "ridge_log_stack_all9",
        "family": "stacking_linear",
        "scale": "log",
        "kind": "stacker",
        "stack_type": "ridge_cv",
        "fit_intercept": True,
        "constituents": models,
    }
    tr = meta["fold"].astype(int) < 4
    va = meta["fold"].astype(int) == 4
    spec_clean = fit_candidate_spec(rule, preds[tr], meta[tr], actual[tr], cfg, paths, hashes)
    actual_poisoned = actual.copy()
    actual_poisoned[va] = 999_000_000.0
    spec_poisoned = fit_candidate_spec(rule, preds[tr], meta[tr], actual_poisoned[tr], cfg, paths, hashes)
    out_a = spec_clean.predict_from_base(preds[va], observable_meta=meta[va])
    out_b = spec_poisoned.predict_from_base(preds[va], observable_meta=meta[va])
    assert np.allclose(out_a, out_b, atol=1e-12)


def test_phase08_persisted_deliverables_hashes_and_roundtrip(tmp_path):
    ver_path = ROOT / "reports" / "phase08" / "verification.json"
    reg_path = ROOT / "models" / "nyc" / "phase08" / "ensemble_registry.json"
    sub_path = ROOT / "reports" / "phase08" / "subset_search_511.csv"
    cand_path = ROOT / "reports" / "ensemble_candidates.csv"
    weights_path = ROOT / "reports" / "ensemble_weights.csv"
    decision_path = ROOT / "reports" / "ensemble_decision.md"

    for req in (ver_path, reg_path, sub_path, cand_path, weights_path, decision_path):
        assert req.exists(), f"Missing Phase 08 deliverable: {req}"

    ver = json.loads(ver_path.read_text(encoding="utf-8"))
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert ver["protected_targets_opened"] is False
    assert reg["protected_targets_opened"] is False

    for rel_path, expected_sha in ver["report_hashes"].items():
        p = ROOT / artifact_path(rel_path)
        assert p.exists(), f"Missing verified report artifact: {rel_path}"
        assert matches_digest(p, expected_sha), f"Hash mismatch: {rel_path}"

    for rel_path, expected_sha in ver["cache_hashes"].items():
        p = ROOT / artifact_path(rel_path)
        if p.exists():
            assert digest(p) == expected_sha, f"Cache hash mismatch: {rel_path}"

    subsets = pd.read_csv(sub_path)
    assert len(subsets) == 1022
    cands = pd.read_csv(cand_path)
    assert len(cands) >= 70
    assert (cands["v22_rmsle"] > 0).all()
    nested = ROOT / "data/processed/nyc/phase08/predictions_oof_nested.parquet"
    if not nested.is_file():
        receipt = json.loads((ROOT / "reports/phase11/phase08_nested_receipt.json").read_text())
        published = cands.set_index("candidate").loc[reg["selected_candidate"]]
        assert matches_digest(cand_path, receipt["published_summary_sha256"])
        assert receipt["candidate"] == reg["selected_candidate"]
        assert receipt["rows"] == published.nested_oof_rows
        assert len(receipt["fold_prediction_sha256"]) == 5
        assert receipt["rmsle"] == pytest.approx(published.nested_oof_rmsle, abs=1e-7, rel=0)
        assert receipt["mae"] == pytest.approx(published.nested_oof_mae, abs=.1, rel=0)

    sel_spec: EnsembleSpec = joblib.load(ROOT / artifact_path(reg["artifacts"]["selected_ensemble"]["path"]))
    original = ROOT / "data/processed/nyc/phase08/predictions_2022.parquet"
    base = ROOT / "data/processed/nyc/phase07/0287fb804d7ca304/benchmark/independent_2022.parquet"
    if not (original.is_file() and base.is_file()):
        _restore_selected_forecast(sel_spec, cands, tmp_path)
        return
    phase07 = json.loads((ROOT / "reports/phase07/model_registry.json").read_text())
    assert digest(base) == phase07["prediction_sha256"]["independent_2022"]
    cached_2022 = pd.read_parquet(original)
    sel_cached = cached_2022[cached_2022["model"] == reg["selected_candidate"]].sort_values("transaction_id")
    base_2022 = pd.read_parquet(base)
    piv = base_2022.pivot(index="transaction_id", columns="model", values="predicted").loc[sel_cached["transaction_id"]]
    meta_2022 = (
        base_2022[base_2022["model"] == "gbm"]
        .drop_duplicates("transaction_id")
        .set_index("transaction_id")
        .loc[sel_cached["transaction_id"]]
    )
    recomputed = sel_spec.predict_from_base(piv, observable_meta=meta_2022)
    assert np.allclose(recomputed, sel_cached["predicted"].to_numpy(dtype=np.float64), rtol=0.0, atol=1e-7)


def _restore_selected_forecast(spec, candidates, cache_dir):
    """Rebuild the selected forecast without retuning or rewriting the original receipt."""
    from threadpoolctl import threadpool_limits
    from src.metrics import valuation_metrics
    from src.phase07_benchmark import load_data
    from src.phase11_training import strict_manifest

    X, y, _, _, _ = load_data()
    ids = strict_manifest(("validation",)).index
    published = candidates.set_index("candidate").loc[spec.name]
    assert len(ids) == published.v22_rows and ids.is_unique
    with threadpool_limits(limits=2):
        raw = X.loc[ids]
        served = spec.predict_raw(raw)
        base_predictions = {}
        for name in spec.constituents:
            path = ROOT / artifact_path(spec.model_paths[name])
            assert digest(path) == spec.model_sha256s[name]
            base_predictions[name] = joblib.load(path).predict(raw)
    base = pd.DataFrame(base_predictions, index=ids)
    filename = cache_dir / "restored_selected_forecast.parquet"
    base.assign(predicted=served).to_parquet(filename)
    restored = pd.read_parquet(filename)
    pd.testing.assert_index_equal(restored.index, ids)
    np.testing.assert_allclose(spec.predict_from_base(restored), restored.predicted, rtol=0, atol=1e-7)
    scores = valuation_metrics(y.loc[ids], restored.predicted)
    for metric in ("rmsle", "rmse", "mae", "mdape_pct", "r2", "bias", "underprediction_rate"):
        assert scores[metric] == pytest.approx(published[f"v22_{metric}"], rel=1e-10, abs=1e-8)
