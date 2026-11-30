import json
from pathlib import Path

import joblib
import numpy as np
from src.portability import artifact_path, matches_digest
import pandas as pd
import pytest

from src.phase03_clean import digest
from src.phase07_benchmark import select_best
from src.phase07_instability import bound_numeric_covariates
from src.phase07_models import NAMES, TRIALS, estimator, recipes
from src.phase07_tuning import dimension, prediction, project


@pytest.mark.parametrize("model", NAMES)
def test_unique_bounded_recipes_and_installed_estimators(model):
    active = recipes(model)
    assert len(active) == TRIALS
    assert len({json.dumps(row, sort_keys=True) for row in active}) == TRIALS
    assert type(estimator(model, active[0])).__name__.endswith(("Regressor", "Ridge"))


def test_pca_is_invariant_to_poisoned_validation_rows():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(70, 7)).astype(np.float32)
    b = rng.normal(size=(8, 7)).astype(np.float32)
    pa, _, projected = project(a, b)
    pb, _, poisoned = project(a, b * 1e6)
    np.testing.assert_array_equal(pa.components_, pb.components_)
    assert dimension(pa, .9) <= dimension(pa, .99)
    assert not np.array_equal(projected, poisoned)


def test_inverse_lower_and_upper_extrapolation_is_finite():
    class Dummy:
        def predict(self, design):
            return np.array([-10_000., 10_000.])

    for power in [-.45, .2, 0.]:
        pred = prediction(Dummy(), np.ones((2, 2)), power, 1750000.)
        assert np.isfinite(pred).all()
        assert pred.tolist() == pytest.approx([1e-6, 1750000.])


def test_trial_selection_weights_rows_before_taking_root():
    frame = pd.DataFrame({"model": "ridge", "trial": [0, 0, 1, 1], "rows": [100, 1, 100, 1],
                          "rmsle": [.2, .9, .4, .1], "inference_seconds": 1,
                          "params": [{"alpha": 1}, {"alpha": 1}, {"alpha": 9}, {"alpha": 9}]})
    assert select_best(frame)["ridge"]["trial"] == 0


@pytest.mark.parametrize("name", NAMES)
def test_candidate_pipeline_serialization_parity(tmp_path, name):
    from src.phase07_benchmark import fit_candidate
    from src.phase07_tuning import transform_design

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(110, 6)), columns=[f"n{x}" for x in range(6)])
    X["category"] = np.where(X.n0 > 0, "A", "B")
    y = pd.Series(400000. + 20000 * X.n0 + 5000 * rng.normal(size=len(X)))
    tr, va = list(range(90)), list(range(90, 110))
    cats = ["category"]
    design = transform_design(X, cats, tr, va)
    candidate, expected, _, _ = fit_candidate(name, recipes(name)[0], X, y, cats, tr, va, design, project(*design[1:]))
    out = tmp_path / "candidate.joblib"
    joblib.dump(candidate, out)
    np.testing.assert_allclose(joblib.load(out).predict(X.loc[va]), expected, rtol=1e-8)


def test_bound_numeric_covariates_uses_training_slice_only():
    frame = pd.DataFrame({"lotfront": [20., 40., 60., 9170.], "boro": ["queens"] * 4}, index=[0, 1, 2, 3])
    bounded = bound_numeric_covariates(frame, ["lotfront"], [0, 1, 2], 0.0, 1.0)
    assert bounded.loc[3, "lotfront"] == 60.0
    assert bounded.loc[0, "lotfront"] == 20.0


def test_phase07_benchmark_and_verification_integrity():
    proof_path = Path("reports/phase07/verification.json")
    assert proof_path.exists()
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    assert proof["search_fits"] == 675
    assert proof["pca_fits"] == 60
    assert proof["alternative_fits"] == 70
    assert proof["seed_fits"] == 70
    assert proof["protected_targets_opened"] is False
    for file_str, expected_hash in proof["report_hashes"].items():
        path = artifact_path(file_str)
        assert path.exists(), f"Missing hashed report: {file_str}"
        assert matches_digest(path, expected_hash), f"Checksum mismatch: {file_str}"

    cv = pd.read_csv("reports/cv_benchmark.csv")
    for part, expected_rows in (("oof", 34201), ("independent_2022", 22393)):
        sub = cv[cv.partition.eq(part)]
        p7 = sub[sub.branch.eq("phase07_common")]
        assert set(p7.model) == set(NAMES)
        assert (p7["rows"] == expected_rows).all()
        assert np.isfinite(p7[["rmsle", "rmse", "mae", "mdape_pct"]]).all().all()


def test_phase07_pca_sweep_and_instability_artifacts():
    pca = pd.read_csv("reports/pca_sweep.csv", dtype={"threshold": str})
    assert len(pca) == 60
    assert set(pca.threshold) == {"off", "0.9", "0.95", "0.99"}
    for (_, _), grp in pca.groupby(["model", "fold"]):
        by_t = grp.set_index("threshold")["components"]
        assert by_t["0.9"] <= by_t["0.95"] <= by_t["0.99"] <= by_t["off"]

    scree = pd.read_csv("reports/phase07/pca_scree.csv")
    assert (scree.variance_ratio >= 0).all()
    assert (scree.groupby("fold").variance_ratio.sum() <= 1.0001).all()

    instab = pd.read_csv("reports/phase07/instability_mitigations.csv")
    p22 = instab[instab.partition.eq("independent_2022")].set_index("variant")
    assert p22.loc["boxcox_uncapped_raw", "over_100m_count"] >= 1
    assert p22.loc["boxcox_input_train_minmax_uncapped", "over_100m_count"] == 0
    assert p22.loc["boxcox_input_train_minmax_uncapped", "rmse"] < p22.loc["boxcox_output_capped_phase07", "rmse"]


def test_phase07_registered_candidates_hash_and_load():
    registry = json.loads(Path("reports/phase07/model_registry.json").read_text(encoding="utf-8"))
    assert set(registry["candidate_models"]) == set(NAMES)
    assert registry["protected_targets_opened"] is False
    for name, item in registry["candidate_models"].items():
        path = artifact_path(item["path"])
        assert path.exists(), f"Missing candidate model artifact for {name}"
        assert digest(path) == item["sha256"]
        assert item["roundtrip_verified"] is True
