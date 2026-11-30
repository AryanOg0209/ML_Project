"""Fixed Phase 11 development comparisons and final pre-calibration refits."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import boxcox
from sklearn.linear_model import HuberRegressor

from src.metrics import valuation_metrics
from src.phase03_clean import digest, policy_digest
from src.phase05_study import SPLITS
from src.phase06_baseline import primary_folds
from src.phase07_benchmark import load_data
from src.phase07_models import NAMES, estimator
from src.phase07_pipeline import ValuationCandidate
from src.phase07_tuning import dimension, project, transform_design
from src.phase09_ablation import load_phase07_params
from src.phase10_robustness import OODDetector
from src.phase11_intervals import METHODS, evaluation, fit_intervals

RULES = Path("configs/phase11_inference.json")
REPORTS = Path("reports/phase11")
LOCK = Path("reports/selection_lock.json")
PRIVATE = Path("data/processed/nyc/phase11")
MODELS = Path("models/nyc/phase11")
TOP = ("gbm", "xgboost", "lightgbm", "forest", "catboost")
BOOST = ("gbm", "xgboost", "lightgbm", "catboost")
NO_LGB = tuple(name for name in TOP if name != "lightgbm")
RECIPES = {
    "top5": ("full", TOP),
    "boost4": ("full", BOOST),
    "gbm": ("full", ("gbm",)),
    "acs_reduced_top5": ("reduced", TOP),
    "acs_reduced_no_lightgbm": ("reduced", NO_LGB),
    "geometry_acs_reduced_no_lightgbm": ("geometry", NO_LGB),
    "recency_geometry_acs_reduced_no_lightgbm": ("recency", NO_LGB),
}
DESIGNS = {"full": TOP, "reduced": TOP, "geometry": NO_LGB, "recency": NO_LGB, "limited": ("gbm",)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def canonical_digest(path):
    from hashlib import sha256

    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def geometry_mask(X, rules):
    low, high = rules["geometry_ratio_bounds"]
    factor = X.lotfront * X.lotdepth / X.lotarea.where(X.lotarea.gt(0))
    return factor.notna() & ~factor.between(low, high)


def design(X, name, rules):
    if name == "full":
        return X
    if name == "limited":
        return X.loc[:, [*rules["limited_fields"], "valuation_month",
                         "building_area_per_unit", "building_area_per_floor", "land_area_per_unit"]]
    subset = X.loc[:, ~X.columns.str.startswith("tract_")].copy()
    if name in {"geometry", "recency"}:
        subset.loc[geometry_mask(X, rules), ["lotfront", "lotdepth"]] = np.nan
    return subset


def limited_input(X, rules):
    masked = X.copy()
    masked.loc[:, ~X.columns.isin(design(X, "limited", rules).columns)] = np.nan
    return masked


def fit_models(X, y, meta, cats, tr, va, params, names, rules, recency=False):
    prep, a, _ = transform_design(X, [c for c in cats if c in X], tr, va)
    train_y = y.loc[tr].to_numpy(float)
    label, power = boxcox(train_y)
    weights = None
    if recency:
        dates = meta.loc[tr, "sale_date"]
        weights = np.exp2(-(dates.max() - dates).dt.days / rules["recency_half_life_days"]).to_numpy()
        weights = weights / weights.mean()
    fitted = {}
    for name in names:
        pca, components, mat = None, 0, a
        if name == "pca_ridge":
            pca, transformed, _ = project(a, a[:1])
            components = dimension(pca, params[name]["variance"])
            mat = transformed[:, :components]
        model = estimator(name, params[name])
        model.fit(mat, label, **({"sample_weight": weights} if weights is not None else {}))
        fitted[name] = ValuationCandidate(model, tuple(X.columns), tuple(c for c in cats if c in X),
                                          prep, pca, components, float(power), float(train_y.max()))
    return fitted


def base_predictions(models, X):
    return pd.DataFrame({name: np.maximum(model.predict(X), 1.) for name, model in models.items()}, index=X.index)


def fit_meta(matrix, y, names):
    if len(names) == 1:
        return None
    return HuberRegressor(alpha=10., epsilon=1.35, max_iter=1000).fit(
        np.log1p(matrix.loc[:, list(names)]), np.log1p(y.loc[matrix.index]))


def stacked(matrix, names, model, cap):
    log = np.log1p(matrix.loc[:, list(names)])
    point = matrix[names[0]].to_numpy() if model is None else np.expm1(
        np.clip(model.predict(log), np.log1p(1.), np.log1p(cap)))
    return point, log.std(axis=1, ddof=0).to_numpy()


def strict_manifest(roles):
    # The evaluation manifest was frozen in Phase 04. Filter to only the requested roles.
    import duckdb

    if not roles or not set(roles) <= {"train", "validation", "calibration"}:
        raise PermissionError("Unknown or sealed role")
    path = SPLITS / "manifest.parquet"
    if digest(path) != read(Path("reports/phase04/verification.json"))["sha256"]["manifest.parquet"]:
        raise ValueError("Strict evaluation manifest changed")
    with duckdb.connect() as con:
        frame = con.read_parquet(str(path)).filter("purge_reason = ''").filter(
            "role IN (" + ", ".join(repr(role) for role in roles) + ")").project(
            "transaction_id, property_hash, sale_date, borough_name, property_type, role"
        ).order("transaction_id").df().set_index("transaction_id", verify_integrity=True)
    return frame


def compare():
    if LOCK.exists():
        from src.phase11_inference import verify_lock

        lock = verify_lock()
        print("Verified existing predictor lock", lock["lock_sha256"], flush=True)
        return
    rules = read(RULES)
    params = load_phase07_params()
    X, y, meta, cats, folds = load_data()
    directory = PRIVATE / "development"
    directory.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    blocks = {}
    masks = {}
    caps = {}
    sources = ["src/phase11_training.py", str(RULES), "reports/phase07/model_registry.json",
               "reports/phase04/verification.json", "reports/phase03/verification.json"]
    key = policy_digest({file: digest(Path(file)) for file in sources})[:20]
    for part, fold, tr, va in primary_folds(folds):
        caps[fold] = float(y.loc[tr].max())
        masked = limited_input(X.loc[va], rules)
        for variant, names in DESIGNS.items():
            file = directory / f"{key}_{fold}_{variant}.parquet"
            if not file.exists():
                fields = design(X, variant, rules)
                models = fit_models(fields, y, meta, cats, tr, va, params, names, rules, variant == "recency")
                block = base_predictions(models, fields.loc[va])
                if variant != "limited":
                    limited_scores = base_predictions(models, design(masked, variant, rules))
                    block = block.join(limited_scores.add_prefix("masked_"))
                block.to_parquet(file.with_suffix(".tmp"))
                file.with_suffix(".tmp").replace(file)
            block = pd.read_parquet(file)
            if block.index.tolist() != va or not np.isfinite(block.to_numpy()).all():
                raise ValueError("Development cache failed alignment")
            blocks[variant, fold] = block.loc[:, list(names)]
            if variant != "limited":
                masks[variant, fold] = block.loc[:, [f"masked_{n}" for n in names]].set_axis(names, axis=1)
        print("Phase 11 development fold", fold, len(tr), len(va), flush=True)
    records = []
    pools = {}
    for name, (variant, constituents) in RECIPES.items():
        for fold in ("2", "3", "4", "5", "2022"):
            previous = range(1, 6 if fold == "2022" else int(fold))
            train = pd.concat([blocks[variant, str(k)] for k in previous])
            fit = fit_meta(train, y, constituents)
            cap = caps[fold]
            for mode, scores in (("full", blocks[variant, fold]), ("masked", masks[variant, fold])):
                point, spread = stacked(scores, constituents, fit, cap)
                pools.setdefault((name, mode), []).append(make_scores(meta, y, scores.index, point, spread, fold))
    for fold in ("2", "3", "4", "5", "2022"):
        scores = blocks["limited", fold]
        pools.setdefault(("limited_gbm", "limited"), []).append(
            make_scores(meta, y, scores.index, scores.gbm.to_numpy(), np.zeros(len(scores)), fold))
    for (name, mode), items in pools.items():
        for part, frame in [("nested_oof", pd.concat(items[:-1])), ("2022_context", items[-1])]:
            records.append({"candidate": name, "mode": mode, "period": part,
                            **valuation_metrics(frame.actual, frame.point),
                            "luxury_median_bias": (frame.point - frame.actual)[frame.actual > 2000000].median(),
                            "low_median_bias": (frame.point - frame.actual)[frame.actual <= 25000].median()})
    evidence = read(Path("reports/phase06/verification.json"))
    baseline_path = Path("reports/phase06/fold_metrics.csv")
    if digest(baseline_path) != evidence["reports"]["reports\\phase06\\fold_metrics.csv"]:
        raise ValueError("Historical baseline report changed")
    baseline = pd.read_csv(baseline_path, dtype={"fold": str}).query("model == 'comparables'")
    for period, folds_to_use in (("nested_oof", ["2", "3", "4", "5"]), ("2022_context", ["2022"])):
        part = baseline[baseline.fold.isin(folds_to_use)]
        records.append({"candidate": "published_comparables", "mode": "full", "period": period,
                        "rows": int(part.rows.sum()), "rmsle": np.sqrt(np.average(part.rmsle**2, weights=part.rows)),
                        "mae": np.average(part.mae, weights=part.rows)})
    result = pd.DataFrame(records)
    result.to_csv(REPORTS / "candidate_comparison.csv", index=False)
    full = result.query("period == 'nested_oof' and mode == 'full' and candidate != 'published_comparables'").copy()
    full["models"] = full.candidate.map(lambda name: len(RECIPES[name][1]))
    rank = full.loc[full.rmsle.le(full.rmsle.min() + rules["near_tie_rmsle"])].sort_values(["models", "rmsle"])
    winner = rank.iloc[0].candidate
    limited_options = result.query("period == 'nested_oof'").set_index(["candidate", "mode"])
    dedicated = limited_options.loc[("limited_gbm", "limited"), "rmsle"]
    masked = limited_options.loc[(winner, "masked"), "rmsle"]
    limited = "limited_gbm" if dedicated <= masked else winner
    pd.concat([*pools[winner, "full"], *pools[winner, "masked"], *pools["limited_gbm", "limited"]],
              keys=["full"] * 5 + ["masked"] * 5 + ["dedicated"] * 5,
              names=["mode", "transaction_id"]).to_parquet(directory / "selected_scores.parquet")
    result.loc[result.candidate.isin((winner, "limited_gbm"))].to_csv(
        "reports/limited_input_study.csv", index=False)
    simulations = []
    methods = {}
    for mode, entries in (("full", pools[winner, "full"]),
                          ("limited", pools["limited_gbm", "limited"] if limited == "limited_gbm" else pools[winner, "masked"])):
        for previous, following in zip(entries[:-2], entries[1:-1]):
            simulations.extend({**row, "mode": mode} for row in evaluation(
                following, fit_intervals(previous, rules), rules, f"oof_{following.fold.iloc[0]}"))
        # Fixed serving rule across both modes. Alternatives remain descriptive
        # unless they improve width and reach the development coverage target.
        table = pd.DataFrame(row for row in simulations if row["mode"] == mode and row["group"] == "overall")
        global_rows = table[table.method.eq("global")]
        base_width = np.average(global_rows.mean_width_usd, weights=global_rows.rows)
        choice = [(base_width, "global")]
        for method in ("adaptive", "borough"):
            part = table[table.method.eq(method)]
            if part.coverage.min() >= rules["coverage"]:
                choice.append((np.average(part.mean_width_usd, weights=part.rows), method))
        methods[mode] = min(choice)[1]
    pd.DataFrame(simulations).to_csv(REPORTS / "development_interval_simulation.csv", index=False)
    selected = {"predictor": winner, "limited": limited, "interval_methods": methods,
                "comparison_sha256": digest(REPORTS / "candidate_comparison.csv"),
                "config_sha256": digest(RULES), "cache_key": key,
                "selection_rule": "nested 2021 chronological folds pooled RMSLE, then fewer estimators within 0.001"}
    write(PRIVATE / "development_selection.json", selected)
    print(json.dumps(selected, indent=2))


def make_scores(meta, y, ids, point, spread, fold):
    return meta.loc[ids, ["borough_name", "property_type", "sale_date"]].assign(
        actual=y.loc[ids], point=point, spread=spread, fold=fold)


def development_comparators(X, y, meta, cats, ids, params, rules):
    """Refit the nine fixed comparator recipes once on all legal development rows."""
    import inspect

    folder = PRIVATE / "comparator_refits"
    folder.mkdir(parents=True, exist_ok=True)
    key = policy_digest({
        "train": policy_digest(ids), "params": params, "fit": inspect.getsource(fit_models),
        "split": digest(SPLITS / "manifest.parquet"),
        "cleaning": canonical_digest("reports/phase03/verification.json"),
        "pipeline": canonical_digest("src/phase07_pipeline.py"),
        "tuning": canonical_digest("src/phase07_tuning.py"),
    })
    manifest = folder / "manifest.json"
    if not manifest.exists():
        fits = fit_models(X, y, meta, cats, ids, ids[:1], params, NAMES, rules)
        evidence = {}
        for name, model in fits.items():
            target = folder / f"{name}.joblib"
            joblib.dump(model, target, compress=3)
            evidence[name] = digest(target)
        write(manifest, {"key": key, "models": evidence})
    record = read(manifest)
    if record["key"] != key or set(record["models"]) != set(NAMES):
        raise ValueError("Comparator cache belongs to a different development fit")
    output = {}
    for name, expected in record["models"].items():
        target = folder / f"{name}.joblib"
        if digest(target) != expected:
            raise ValueError("Cached development comparator changed")
        output[name] = joblib.load(target)
    return output


def prefit():
    X, y, meta, cats, _ = load_data()
    ids = strict_manifest(("train", "validation")).index.tolist()
    development_comparators(X, y, meta, cats, ids, load_phase07_params(), read(RULES))
    print("Checksum-verified nine final development comparator refits", flush=True)


def fit_final():
    from datetime import datetime, timezone
    from importlib.metadata import version

    if LOCK.exists():
        raise FileExistsError("Predictor already locked")
    spec = read(PRIVATE / "development_selection.json")
    if digest(RULES) != spec["config_sha256"] or digest(REPORTS / "candidate_comparison.csv") != spec["comparison_sha256"]:
        raise ValueError("Development selection inputs changed")
    rules, params = read(RULES), load_phase07_params()
    X, y, meta, cats, folds = load_data()
    train = strict_manifest(("train", "validation"))
    ids = train.index.tolist()
    if train.sale_date.max().year != 2022 or len(ids) != 73299:
        raise ValueError("Unexpected final development cohort")
    variant, constituents = RECIPES[spec["predictor"]]
    fields = design(X, variant, rules)
    MODELS.mkdir(parents=True, exist_ok=True)
    comparators = development_comparators(X, y, meta, cats, ids, params, rules)
    names = {f"full_{name}": model for name, model in comparators.items()}
    if variant != "full":
        names.update({f"{variant}_{name}": model for name, model in fit_models(
            fields, y, meta, cats, ids, ids[:1], params, constituents, rules, variant == "recency").items()})
    if spec["limited"] == "limited_gbm":
        names["limited_gbm"] = fit_models(design(X, "limited", rules), y, meta, cats,
                                         ids, ids[:1], params, ("gbm",), rules)["gbm"]
    artifacts = {}
    for name, model in names.items():
        target = MODELS / f"{name}.joblib"
        joblib.dump(model, target, compress=3)
        original = X if name.startswith("full_") else design(X, name.split("_", 1)[0], rules)
        sample = original.loc[ids[::901]]
        np.testing.assert_allclose(joblib.load(target).predict(sample), model.predict(sample), rtol=1e-8)
        artifacts[str(target).replace("\\", "/")] = digest(target)
    directory = PRIVATE / "development"
    folds_by_name = list(primary_folds(folds))
    oof = pd.concat([pd.read_parquet(directory / f"{spec['cache_key']}_{fold}_{variant}.parquet")[list(constituents)]
                     for part, fold, _, _ in folds_by_name if part == "oof"])
    # 2022 predictions used here are out-of-sample with respect to their base fits.
    v22 = pd.read_parquet(directory / f"{spec['cache_key']}_2022_{variant}.parquet")[list(constituents)]
    meta_fit = fit_meta(pd.concat([oof, v22]), y, constituents)
    detector = OODDetector().fit(X.loc[ids], oof)
    strata = train.groupby(["borough_name", "property_type"]).size()
    full_oof = pd.concat([
        pd.read_parquet(directory / f"{spec['cache_key']}_{fold}_full.parquet")[list(TOP)]
        for _, fold, _, _ in folds_by_name
    ])
    stack_comparators = {}
    for name, members in (("top5", TOP), ("boost4", BOOST)):
        comparator = fit_meta(full_oof, y, members)
        stack_comparators[name] = {"models": [f"full_{member}" for member in members],
                                   "weights": comparator.coef_.tolist(),
                                   "intercept": float(comparator.intercept_)}
    locations = X.loc[ids, ["latitude", "longitude"]].dropna()
    grid = np.floor(locations / .02).astype(int)
    grid = grid.assign(borough=train.loc[grid.index, "borough_name"])
    spatial = grid.value_counts()
    policy = {
        "meta": None if meta_fit is None else {"weights": meta_fit.coef_.tolist(), "intercept": float(meta_fit.intercept_)},
        "max_training_price": float(y.loc[ids].max()),
        "ood": {"numeric_bounds": detector.numeric_bounds,
                "known_categories": {k: sorted(v) for k, v in detector.known_categories.items()},
                "boost4_spread_p95": detector.boost4_spread_p95, "missing_threshold": detector.missing_threshold},
        "supported_borough_types": [f"{borough}/{kind}" for (borough, kind), count in strata.items()
                                    if count >= rules["minimum_segment_rows"]],
        "supported_spatial_cells": [f"{borough}/{lat}/{lon}" for (lat, lon, borough), count in spatial.items()
                                    if count >= 10],
        "stack_comparators": stack_comparators,
        "global_mean_baseline_usd": float(y.loc[ids].mean()),
        "global_median_baseline_usd": float(y.loc[ids].median()),
    }
    trained = MODELS / "fitted_policy.json"
    write(trained, policy)
    artifacts[trained.as_posix()] = canonical_digest(trained)
    from src.phase05_historical_encoding import EVIDENCE
    from src.phase11_comparables import fit_reference

    comparable_reference = None
    if EVIDENCE.is_file():
        previous = read(Path("reports/phase05/acris_evidence.json"))
        expected = previous["sha256"]
        provenance = "Phase 05 exact reference"
        if digest(EVIDENCE) != expected:
            recovered = read(EVIDENCE.with_name("recovered_evidence.json"))
            if (recovered["protected_targets_opened"] or recovered["source"] != previous["source"]
                    or recovered["date_bound"] != previous["date_bound"]):
                raise ValueError("Invalid ACRIS recovery provenance")
            expected = recovered["sha256"]
            provenance = "independent publisher recovery, same filters"
        reference = PRIVATE / "comparable_reference.parquet"
        method, count = fit_reference(X, y, meta, train.index, rules, REPORTS, reference,
                                      [(fold, tr, va) for part, fold, tr, va in folds_by_name if part == "oof"],
                                      expected)
        artifacts[reference.as_posix()] = digest(reference)
        comparable_reference = {"path": reference.as_posix(), "method": method,
                                "rows": count, "source_sha256": expected, "provenance": provenance}
    metadata = {**spec, "rules": rules, "base_model_recipes": params, "seed": 42,
                "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "dependencies": {name: version(name) for name in (
                    "scikit-learn", "pandas", "numpy", "scipy", "joblib", "lightgbm", "xgboost", "catboost")},
                "training_rows": len(train), "training_roles": train.role.value_counts().to_dict(),
                "training_id_hash": policy_digest(ids), "training_max_date": str(train.sale_date.max().date()),
                "variant": variant, "constituents": constituents, "feature_order": list(fields.columns),
                "raw_feature_schema": list(X.columns), "categories": cats,
                "data_manifest_sha256": digest(SPLITS / "manifest.parquet"),
                "fold_manifest_sha256": digest(SPLITS / "folds.parquet"),
                "canonical_schema_sha256": canonical_digest("reports/phase03/canonical_schema.csv"),
                "preprocessing": "fold-local median and one-hot, PCA only for pca_ridge, fitted Box-Cox price transform",
                "interval_modes": ["full", "limited"], "artifacts": artifacts,
                "comparable_reference": comparable_reference,
                "rules_canonical_sha256": canonical_digest(RULES),
                "development_scores_sha256": digest(directory / "selected_scores.parquet"),
                "source_hashes": {file: canonical_digest(file) for file in (
                    "src/phase11_training.py", "src/phase11_intervals.py", "src/phase11_inference.py",
                    "src/phase11_calibrate.py", "src/phase11_comparables.py", "src/phase05_study.py", "src/phase07_models.py",
                    "src/phase07_pipeline.py", "src/phase07_tuning.py", "src/phase10_robustness.py")},
                "calibration_targets_opened": False, "final_targets_opened": False}
    write(MODELS / "metadata.json", metadata)
    write(LOCK, {**metadata, "lock_sha256": policy_digest(metadata)})
    print("Frozen predictor", spec["predictor"], policy_digest(metadata), flush=True)
