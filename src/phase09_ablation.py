"""Phase 09 Analysis A: Feature dependency graph, group ablations, and train-only MI selection."""
from __future__ import annotations

import gc
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import boxcox as forward_boxcox
from scipy.stats import boxcox, spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import ParameterSampler
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase05_study import development, normalized
from src.phase06_baseline import primary_folds
from src.phase06_uncertainty import paired_intervals
from src.phase07_models import NAMES, estimator, grid
from src.phase07_tuning import CACHE, cache_fingerprint, dimension, prediction, project, transform_design

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "phase09_analysis.json"
PHASE07_REGISTRY = ROOT / "reports" / "phase07" / "model_registry.json"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load frozen Phase 09 analysis configuration."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_phase07_params() -> dict[str, dict[str, Any]]:
    """Load verified Phase 07 winning hyperparameters per candidate model."""
    reg = json.loads(PHASE07_REGISTRY.read_text(encoding="utf-8"))
    return {name: dict(info["params"]) for name, info in reg["candidate_models"].items()}


def build_feature_groups(columns: list[str], config: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """Assign every canonical model column to its unambiguous semantic domain group."""
    cfg = config or load_config()
    groups: dict[str, list[str]] = {
        k: [c for c in cols if c in columns]
        for k, cols in cfg["feature_groups"].items()
    }
    acs_cols = sorted([c for c in columns if c.startswith("tract_")])
    groups["acs_tract_context"] = acs_cols
    assigned = [c for cols in groups.values() for c in cols]
    missing = [c for c in columns if c not in assigned]
    if missing:
        raise ValueError(f"Unassigned canonical columns in feature groups: {missing}")
    if len(assigned) != len(set(assigned)) or len(assigned) != len(columns):
        raise ValueError("Duplicate or mismatched feature group assignment detected")
    return groups


def resolve_removed_columns(
    direct_remove: list[str],
    all_columns: list[str],
    config: dict[str, Any] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Remove direct columns and transitively cascade to any engineered descendants."""
    cfg = config or load_config()
    deps: dict[str, list[str]] = cfg["derived_dependencies"]
    direct_set = set(direct_remove) & set(all_columns)
    transitive_set: set[str] = set()
    changed = True
    current_removed = set(direct_set)
    while changed:
        changed = False
        for child, parents in deps.items():
            if child in all_columns and child not in current_removed and any(p in current_removed for p in parents):
                current_removed.add(child)
                transitive_set.add(child)
                changed = True
    kept = [c for c in all_columns if c not in current_removed]
    return kept, sorted(direct_set), sorted(transitive_set)


def build_ablation_conditions(columns: list[str], config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Construct complete leave-one-group-out, proxy-bundle, and group-only matrix."""
    cfg = config or load_config()
    groups = build_feature_groups(columns, cfg)
    conditions: list[dict[str, Any]] = []

    conditions.append({
        "condition": "full_59",
        "mode": "baseline",
        "target_group": "all",
        "kept_columns": list(columns),
        "direct_removed": [],
        "transitive_removed": [],
    })

    for grp_name, grp_cols in groups.items():
        kept, direct, trans = resolve_removed_columns(grp_cols, columns, cfg)
        conditions.append({
            "condition": f"minus_{grp_name}",
            "mode": "leave_one_group_out",
            "target_group": grp_name,
            "kept_columns": kept,
            "direct_removed": direct,
            "transitive_removed": trans,
        })

    # Combined location + ACS socioeconomic bundle to expose spatial substitution
    loc_acs_remove = groups["location_coords"] + groups["acs_tract_context"]
    kept, direct, trans = resolve_removed_columns(loc_acs_remove, columns, cfg)
    conditions.append({
        "condition": "minus_location_and_acs",
        "mode": "leave_bundle_out",
        "target_group": "location_coords+acs_tract_context",
        "kept_columns": kept,
        "direct_removed": direct,
        "transitive_removed": trans,
    })

    # Core group-only experiments
    group_only_specs = [
        ("only_size_and_units_raw", groups["size_and_units"]),
        ("only_size_with_engineered", groups["size_and_units"] + groups["engineered_ratios"]),
        ("only_structure_and_age", groups["structure_and_age"]),
        ("only_zoning", groups["zoning"]),
        ("only_location_coords", groups["location_coords"]),
        ("only_acs_tract_context", groups["acs_tract_context"]),
        ("only_pluto_physical_raw", groups["size_and_units"] + groups["structure_and_age"] + groups["zoning"]),
    ]
    for name, keep_cols in group_only_specs:
        keep_ordered = [c for c in columns if c in set(keep_cols)]
        removed_all = [c for c in columns if c not in set(keep_ordered)]
        conditions.append({
            "condition": name,
            "mode": "group_only",
            "target_group": name.replace("only_", ""),
            "kept_columns": keep_ordered,
            "direct_removed": removed_all,
            "transitive_removed": [],
        })
    return conditions


def compute_training_mi_ranking(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    categoricals: list[str],
    columns: list[str] | None = None,
    config: dict[str, Any] | None = None,
    seed: int = 42,
    sample_cap: int = 24000,
) -> pd.DataFrame:
    """Rank canonical features strictly using training-fold Mutual Information on log1p(price)."""
    cfg = config or load_config()
    cols = list(columns) if columns is not None else list(X_train.columns)
    groups = build_feature_groups(cols, cfg)
    col_to_group = {c: grp for grp, mems in groups.items() for c in mems}

    sub = X_train.loc[:, cols]
    y_arr = np.log1p(np.maximum(y_train.to_numpy(dtype=np.float64), 0.0))
    if sample_cap and len(sub) > sample_cap:
        rng = np.random.default_rng(seed)
        take = np.sort(rng.choice(len(sub), size=sample_cap, replace=False))
        sub = sub.iloc[take]
        y_arr = y_arr[take]

    encoded = np.empty((len(sub), len(cols)), dtype=np.float64)
    discrete_mask = np.zeros(len(cols), dtype=bool)
    cat_set = set(categoricals)
    for idx, col in enumerate(cols):
        s = sub[col]
        if col in cat_set or str(s.dtype) in {"object", "category", "string"}:
            filled = s.astype(str).replace({"nan": "__MISSING__", "None": "__MISSING__", "<NA>": "__MISSING__"})
            codes, _ = pd.factorize(filled, sort=True)
            encoded[:, idx] = codes.astype(np.float64)
            discrete_mask[idx] = True
        else:
            num = pd.to_numeric(s, errors="coerce")
            med = float(num.median()) if num.notna().any() else 0.0
            encoded[:, idx] = num.fillna(med).to_numpy(dtype=np.float64)

    mi_vals = mutual_info_regression(
        encoded,
        y_arr,
        discrete_features=discrete_mask,
        n_neighbors=5,
        random_state=seed,
    )
    df = pd.DataFrame({
        "feature": cols,
        "group": [col_to_group[c] for c in cols],
        "is_categorical": discrete_mask,
        "mi_log1p": np.asarray(mi_vals, dtype=np.float64),
    }).sort_values(["mi_log1p", "feature"], ascending=[False, True]).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df[["rank", "feature", "group", "is_categorical", "mi_log1p"]]


def compute_group_proxy_correlations(
    X_train: pd.DataFrame,
    categoricals: list[str],
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Measure cross-group Spearman max-|r| proxy redundancy strictly on training numerics."""
    cfg = config or load_config()
    groups = build_feature_groups(list(X_train.columns), cfg)
    num_cols = [c for c in X_train.columns if c not in categoricals]
    mat = X_train[num_cols].apply(lambda s: s.fillna(s.median())).to_numpy(dtype=np.float64)
    corr, _ = spearmanr(mat, axis=0)
    corr_df = pd.DataFrame(np.abs(corr), index=num_cols, columns=num_cols).fillna(0.0)
    rows = []
    for grp, members in groups.items():
        grp_nums = [c for c in members if c in corr_df.index]
        other_nums = [c for c in num_cols if c not in members]
        if not grp_nums or not other_nums:
            rows.append({
                "group": grp,
                "numeric_features": len(grp_nums),
                "max_abs_spearman_to_other_group": np.nan,
                "strongest_feature_in_group": "",
                "strongest_external_proxy": "",
            })
            continue
        block = corr_df.loc[grp_nums, other_nums]
        max_idx = block.stack().idxmax()
        rows.append({
            "group": grp,
            "numeric_features": len(grp_nums),
            "max_abs_spearman_to_other_group": float(block.loc[max_idx[0], max_idx[1]]),
            "strongest_feature_in_group": str(max_idx[0]),
            "strongest_external_proxy": str(max_idx[1]),
        })
    return pd.DataFrame(rows).sort_values("max_abs_spearman_to_other_group", ascending=False)


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)
    sha = digest(path)
    path.with_suffix(".sha256").write_text(sha, encoding="utf-8")
    return sha


def _fit_fold_predictions(
    X_sub: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    cats_sub: list[str],
    train_folds: list[tuple[str, str, list[str], list[str]]],
    models: list[str],
    params_map: dict[str, dict[str, Any]],
    partitions: tuple[str, ...],
    seed: int = 42,
) -> pd.DataFrame:
    """Fit requested models across requested partitions on X_sub without touching protected splits."""
    rows: list[pd.DataFrame] = []
    want_parts = set(partitions)
    for part, fold_name, tr, va in train_folds:
        if part not in want_parts:
            continue
        y_tr = y.loc[tr].to_numpy(dtype=np.float64)
        labels, power = boxcox(y_tr)
        cap = float(y_tr.max())
        _, a, b = transform_design(X_sub, cats_sub, tr, va)
        pca = None
        pa = pb = None
        if "pca_ridge" in models:
            pca, pa, pb = project(a, b)
        base_meta = meta.loc[va, ["property_hash", "price_segment", "borough_name", "property_type"]].copy()
        for model_name in models:
            p = dict(params_map[model_name])
            tr_mat, va_mat = a, b
            if model_name == "pca_ridge":
                comp = dimension(pca, p["variance"])
                tr_mat, va_mat = pa[:, :comp], pb[:, :comp]
            est = estimator(model_name, p, seed=seed)
            t0 = perf_counter()
            est.fit(tr_mat, labels)
            fit_s = perf_counter() - t0
            t1 = perf_counter()
            pred = prediction(est, va_mat, power, cap)
            inf_s = perf_counter() - t1
            blk = base_meta.assign(
                partition=part,
                fold=str(fold_name),
                model=model_name,
                actual=y.loc[va].to_numpy(dtype=np.float64),
                predicted=pred,
                fit_seconds=fit_s,
                inference_seconds=inf_s,
            ).reset_index()
            rows.append(blk)
            del est
        del a, b, pa, pb, pca
        gc.collect()
    return pd.concat(rows, ignore_index=True)


def _fit_huber_stack_from_preds(pred_df: pd.DataFrame, constituents: tuple[str, ...]) -> pd.DataFrame | None:
    """Fit Huber log stacker on nested OOF (folds 2..5) and evaluate on nested OOF & 2022."""
    oof_sub = pred_df[pred_df["partition"] == "oof"]
    v22_sub = pred_df[pred_df["partition"] == "independent_2022"]
    if oof_sub.empty or v22_sub.empty:
        return None
    if not set(constituents).issubset(set(oof_sub["model"].unique())):
        return None

    piv_oof = oof_sub.pivot(index="transaction_id", columns="model", values="predicted")[list(constituents)]
    meta_oof = oof_sub[oof_sub["model"] == constituents[0]].set_index("transaction_id").loc[piv_oof.index]
    piv_22 = v22_sub.pivot(index="transaction_id", columns="model", values="predicted")[list(constituents)]
    meta_22 = v22_sub[v22_sub["model"] == constituents[0]].set_index("transaction_id").loc[piv_22.index]

    nested_frames = []
    oof_folds = sorted(meta_oof["fold"].astype(str).unique(), key=int)
    for eval_fold in oof_folds:
        if eval_fold == "1":
            continue
        tr_mask = meta_oof["fold"].astype(str).to_numpy().astype(int) < int(eval_fold)
        va_mask = meta_oof["fold"].astype(str).to_numpy() == eval_fold
        if tr_mask.sum() < 20 or va_mask.sum() == 0:
            continue
        X_tr = np.log1p(np.maximum(piv_oof.iloc[tr_mask].to_numpy(dtype=np.float64), 0.0))
        y_tr = np.log1p(np.maximum(meta_oof["actual"].iloc[tr_mask].to_numpy(dtype=np.float64), 0.0))
        X_va = np.log1p(np.maximum(piv_oof.iloc[va_mask].to_numpy(dtype=np.float64), 0.0))
        hub = HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=1000).fit(X_tr, y_tr)
        pred_va = np.maximum(np.expm1(np.clip(hub.predict(X_va), -20.0, 25.0)), 1.0)
        blk = meta_oof.iloc[va_mask].copy()
        blk["predicted"] = pred_va
        blk["model"] = "huber_log_stack_top5"
        blk["partition"] = "nested_oof"
        nested_frames.append(blk.reset_index())

    X_all = np.log1p(np.maximum(piv_oof.to_numpy(dtype=np.float64), 0.0))
    y_all = np.log1p(np.maximum(meta_oof["actual"].to_numpy(dtype=np.float64), 0.0))
    hub_full = HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=1000).fit(X_all, y_all)
    X_22 = np.log1p(np.maximum(piv_22.to_numpy(dtype=np.float64), 0.0))
    pred_22 = np.maximum(np.expm1(np.clip(hub_full.predict(X_22), -20.0, 25.0)), 1.0)
    blk_22 = meta_22.copy()
    blk_22["predicted"] = pred_22
    blk_22["model"] = "huber_log_stack_top5"
    return pd.concat([*nested_frames, blk_22.reset_index()], ignore_index=True)


def run_ablation_and_selection(profile: str = "full") -> dict[str, Any]:
    """Execute Phase 09 Analysis A (group ablations, MI selection, re-tune check, proxy analysis)."""
    cfg = load_config()
    params_map = load_phase07_params()
    fp = cfg["phase07_fingerprint"]
    cache_root = ROOT / cfg["cache_dir"]
    cache_root.mkdir(parents=True, exist_ok=True)
    rep_dir = ROOT / cfg["reports_dir"]
    rep_dir.mkdir(parents=True, exist_ok=True)

    X_raw, y, meta, cats, folds = development()
    X = normalized(X_raw, cats)
    train_folds = list(primary_folds(folds))
    all_cols = list(X.columns)
    tr_22, va_22 = train_folds[-1][2:]

    # Load verified Phase 07 & Phase 08 full_59 baseline predictions (zero refit needed)
    bench_dir = CACHE / fp / "benchmark"
    p07_oof = pd.read_parquet(bench_dir / "oof.parquet")
    p07_22 = pd.read_parquet(bench_dir / "independent_2022.parquet")
    p08_oof = pd.read_parquet(ROOT / "data" / "processed" / "nyc" / "phase08" / "predictions_oof_nested.parquet")
    p08_22 = pd.read_parquet(ROOT / "data" / "processed" / "nyc" / "phase08" / "predictions_2022.parquet")
    p07_full = pd.concat([p07_oof, p07_22], ignore_index=True)
    p08_sel_full = pd.concat([
        p08_oof[p08_oof["model"] == cfg["provisional_ensemble"]].assign(partition="nested_oof"),
        p08_22[p08_22["model"] == cfg["provisional_ensemble"]],
    ], ignore_index=True)

    # 1. Dependency table + cross-group proxy correlations
    dep_rows = [
        {"engineered_feature": child, "depends_on": ",".join(parents)}
        for child, parents in cfg["derived_dependencies"].items()
    ]
    pd.DataFrame(dep_rows).to_csv(rep_dir / "dependency_graph.csv", index=False)
    proxy_df = compute_group_proxy_correlations(X.loc[tr_22], cats, cfg)
    proxy_df.to_csv(rep_dir / "group_proxy_correlations.csv", index=False)

    # 2. Group Ablation Experiments
    conditions = build_ablation_conditions(all_cols, cfg)
    if profile == "smoke":
        conditions = [c for c in conditions if c["condition"] in {"full_59", "minus_engineered_ratios", "minus_acs_tract_context"}]

    oof_fast_models = cfg["oof_ablation_models"] if profile == "full" else ["ridge", "lightgbm"]
    all9_val22_set = set(cfg["full_val22_all9_conditions"])
    ens_refit_set = set(cfg["ensemble_refit_conditions"]) if profile == "full" else set()
    ablation_summary_rows: list[dict[str, Any]] = []
    ablation_paired_frames: list[pd.DataFrame] = []

    full_ref_oof = p07_oof.copy()
    full_ref_22 = p07_22.copy()

    for cond in conditions:
        cname = cond["condition"]
        kept = cond["kept_columns"]
        cats_sub = [c for c in cats if c in kept]
        pq_path = cache_root / f"ablation_{cname}.parquet"
        sha_path = pq_path.with_suffix(".sha256")

        if cname == "full_59":
            cond_df = pd.concat([p07_full, p08_sel_full], ignore_index=True)
        elif pq_path.exists() and sha_path.exists() and digest(pq_path) == sha_path.read_text(encoding="utf-8"):
            cond_df = pd.read_parquet(pq_path)
        else:
            frames = []
            oof_df = _fit_fold_predictions(
                X.loc[:, kept], y, meta, cats_sub, train_folds, oof_fast_models, params_map, ("oof",), cfg["seed"]
            )
            frames.append(oof_df)

            if profile == "full" and cname in all9_val22_set:
                val22_models = list(NAMES)
            elif profile == "full":
                val22_models = sorted(set(oof_fast_models) | {"forest", "pca_ridge"})
            else:
                val22_models = oof_fast_models
            val22_df = _fit_fold_predictions(
                X.loc[:, kept], y, meta, cats_sub, train_folds, val22_models, params_map, ("independent_2022",), cfg["seed"]
            )
            frames.append(val22_df)

            # Refit remaining top5 (gbm + forest) across OOF if in ensemble_refit_set so we score genuine ensemble ablation
            if cname in {"minus_engineered_ratios", "minus_acs_tract_context", "minus_location_coords", "minus_location_and_acs"} and cname in ens_refit_set:
                missing_top5_oof = [m for m in ("gbm", "forest") if m not in oof_fast_models]
                if missing_top5_oof:
                    top5_extra = _fit_fold_predictions(
                        X.loc[:, kept], y, meta, cats_sub, train_folds, missing_top5_oof, params_map, ("oof",), cfg["seed"]
                    )
                    frames.append(top5_extra)
            cond_df = pd.concat(frames, ignore_index=True)
            # Fit huber_log_stack_top5 cleanly if all 5 OOF + 2022 constituents exist, else boost3 (xgb+lgbm+cb)
            ens_blk = _fit_huber_stack_from_preds(cond_df, ("gbm", "xgboost", "lightgbm", "forest", "catboost"))
            if ens_blk is not None:
                cond_df = pd.concat([cond_df, ens_blk], ignore_index=True)
            boost3_blk = _fit_huber_stack_from_preds(cond_df, ("xgboost", "lightgbm", "catboost"))
            if boost3_blk is not None:
                boost3_blk["model"] = "huber_log_stack_boost3"
                cond_df = pd.concat([cond_df, boost3_blk], ignore_index=True)
            _atomic_write_parquet(cond_df, pq_path)

        # Summarize metrics + delta vs full_59
        for (part, mname), grp in cond_df.groupby(["partition", "model"]):
            met = valuation_metrics(grp["actual"], grp["predicted"])
            base_part = "nested_oof" if part == "nested_oof" else part
            ref_src = p08_sel_full if mname == cfg["provisional_ensemble"] else p07_full
            ref_grp = ref_src[(ref_src["partition"] == base_part) & (ref_src["model"] == mname)]
            delta_rmsle = np.nan
            delta_mae = np.nan
            delta_r2 = np.nan
            if not ref_grp.empty:
                ref_met = valuation_metrics(ref_grp["actual"], ref_grp["predicted"])
                delta_rmsle = float(met["rmsle"] - ref_met["rmsle"])
                delta_mae = float(met["mae"] - ref_met["mae"])
                delta_r2 = float(met["r2"] - ref_met["r2"])
            ablation_summary_rows.append({
                "condition": cname,
                "mode": cond["mode"],
                "target_group": cond["target_group"],
                "kept_feature_count": len(kept),
                "direct_removed": "|".join(cond["direct_removed"]),
                "transitive_removed": "|".join(cond["transitive_removed"]),
                "partition": part,
                "model": mname,
                **met,
                "delta_rmsle_vs_full": delta_rmsle,
                "delta_mae_vs_full": delta_mae,
                "delta_r2_vs_full": delta_r2,
                "fit_seconds": float(grp["fit_seconds"].sum()) if "fit_seconds" in grp.columns and grp["fit_seconds"].notna().any() else np.nan,
            })

        # Paired block-bootstrap intervals on 2022 for key models (ablated minus full_59)
        if cname != "full_59":
            key_models = [m for m in ("ridge", "lightgbm", "catboost", "gbm", "huber_log_stack_top5", "huber_log_stack_boost3") if m in cond_df[cond_df["partition"] == "independent_2022"]["model"].values]
            paired_inputs = []
            for mname in key_models:
                a_df = cond_df[(cond_df["partition"] == "independent_2022") & (cond_df["model"] == mname)].set_index("transaction_id")
                if mname == cfg["provisional_ensemble"]:
                    r_df = p08_22[p08_22["model"] == mname].set_index("transaction_id")
                elif mname == "huber_log_stack_boost3":
                    ref_boost3 = _fit_huber_stack_from_preds(p07_full, ("xgboost", "lightgbm", "catboost"))
                    r_df = ref_boost3[ref_boost3["partition"] == "independent_2022"].set_index("transaction_id")
                else:
                    r_df = full_ref_22[full_ref_22["model"] == mname].set_index("transaction_id")
                common_idx = a_df.index.intersection(r_df.index)
                sale_dates = meta.loc[common_idx, "sale_date"]
                for lbl, frame_src in (("ablated", a_df), ("full_59", r_df)):
                    paired_inputs.append(pd.DataFrame({
                        "transaction_id": common_idx,
                        "sale_date": sale_dates.to_numpy(),
                        "partition": cname,
                        "model": f"{mname}:{lbl}",
                        "actual": frame_src.loc[common_idx, "actual"].to_numpy(dtype=np.float64),
                        "predicted": frame_src.loc[common_idx, "predicted"].to_numpy(dtype=np.float64),
                    }))
            if paired_inputs:
                pin = pd.concat(paired_inputs, ignore_index=True)
                pi = paired_intervals(pin, repetitions=cfg["bootstrap_blocks"] if profile == "full" else 200, seed=cfg["seed"])
                pi["ablation_condition"] = cname
                pi["base_model"] = pi["model"].str.split(":").str[0]
                ablation_paired_frames.append(pi)

    # Summarize full_59 reference also for boost3 cleanly
    p07_boost3 = _fit_huber_stack_from_preds(p07_full, ("xgboost", "lightgbm", "catboost"))
    if p07_boost3 is not None:
        p07_boost3["model"] = "huber_log_stack_boost3"
        for part, grp in p07_boost3.groupby("partition"):
            met = valuation_metrics(grp["actual"], grp["predicted"])
            ablation_summary_rows.append({
                "condition": "full_59",
                "mode": "baseline",
                "target_group": "all",
                "kept_feature_count": len(all_cols),
                "direct_removed": "",
                "transitive_removed": "",
                "partition": part,
                "model": "huber_log_stack_boost3",
                **met,
                "delta_rmsle_vs_full": 0.0,
                "delta_mae_vs_full": 0.0,
                "delta_r2_vs_full": 0.0,
                "fit_seconds": np.nan,
            })

    ablation_df = pd.DataFrame(ablation_summary_rows).sort_values(["partition", "model", "condition"])
    ablation_df.to_csv(ROOT / "reports" / "ablation_groups.csv", index=False)
    ablation_df.to_csv(rep_dir / "ablation_groups.csv", index=False)
    if ablation_paired_frames:
        pd.concat(ablation_paired_frames, ignore_index=True).to_csv(rep_dir / "ablation_paired_intervals.csv", index=False)

    # 3. Train-fold-only Mutual Information Feature Selection Curve
    mi_rows = []
    mi_fold_rankings = {}
    for part, fold_name, tr, _ in train_folds:
        rank_path = cache_root / f"mi_rank_{part}_{fold_name}.parquet"
        if rank_path.exists():
            rk = pd.read_parquet(rank_path)
        else:
            rk = compute_training_mi_ranking(X.loc[tr], y.loc[tr], cats, all_cols, cfg, seed=cfg["seed"])
            rk.to_parquet(rank_path, index=False)
        rk["partition"] = part
        rk["fold"] = str(fold_name)
        mi_fold_rankings[(part, str(fold_name))] = rk
        mi_rows.append(rk)
    mi_all_df = pd.concat(mi_rows, ignore_index=True)
    mi_all_df.to_csv(rep_dir / "mi_fold_rankings.csv", index=False)

    # Evaluate top-k curves (k in [3, 10, 20, 35, 50, 59]) using strictly fold-specific top-k
    k_grid = [int(k) for k in cfg["mi_k_grid"]] if profile == "full" else [10, 35, 59]
    mi_oof_models = cfg["mi_oof_models"] if profile == "full" else ["ridge", "lightgbm"]
    mi_22_models = cfg["mi_val22_models"] if profile == "full" else ["ridge", "lightgbm"]
    sel_rows: list[dict[str, Any]] = []

    for k in k_grid:
        sel_cache = cache_root / f"mi_k{k}.parquet"
        sel_sha = sel_cache.with_suffix(".sha256")
        if k == len(all_cols):
            k_df = p07_full.copy()
        elif sel_cache.exists() and sel_sha.exists() and digest(sel_cache) == sel_sha.read_text(encoding="utf-8"):
            k_df = pd.read_parquet(sel_cache)
        else:
            fold_blks = []
            # Each OOF fold uses ONLY its own training fold's top-k ranking
            for part, fold_name, tr, va in train_folds[:-1]:
                rk = mi_fold_rankings[(part, str(fold_name))]
                top_cols = rk.head(k)["feature"].tolist()
                cats_k = [c for c in cats if c in top_cols]
                blk = _fit_fold_predictions(
                    X.loc[:, top_cols], y, meta, cats_k, [(part, fold_name, tr, va)], mi_oof_models, params_map, ("oof",), cfg["seed"]
                )
                fold_blks.append(blk)
            # Independent 2022 uses strictly 2019-2021 training MI ranking
            rk22 = mi_fold_rankings[("independent_2022", "2022")]
            top_cols_22 = rk22.head(k)["feature"].tolist()
            cats_22 = [c for c in cats if c in top_cols_22]
            models_22_k = list(mi_22_models)
            if profile == "full" and k in set(int(v) for v in cfg.get("mi_gbm_k_grid", [])) and "gbm" not in models_22_k:
                models_22_k.append("gbm")
            blk22 = _fit_fold_predictions(
                X.loc[:, top_cols_22], y, meta, cats_22, [train_folds[-1]], models_22_k, params_map, ("independent_2022",), cfg["seed"]
            )
            fold_blks.append(blk22)
            k_df = pd.concat(fold_blks, ignore_index=True)
            _atomic_write_parquet(k_df, sel_cache)

        top22_names = "|".join(mi_fold_rankings[("independent_2022", "2022")].head(min(k, 10))["feature"].tolist())
        for (part, mname), grp in k_df.groupby(["partition", "model"]):
            met = valuation_metrics(grp["actual"], grp["predicted"])
            sel_rows.append({
                "selection_method": "train_mi_topk",
                "k": k,
                "tuned_for_subset": False,
                "partition": part,
                "model": mname,
                "top_features_prefix": top22_names,
                **met,
                "fit_seconds": float(grp["fit_seconds"].sum()) if "fit_seconds" in grp.columns and grp["fit_seconds"].notna().any() else np.nan,
            })

    # Re-tuned check on compact k=35 subset (per Masterplan §14A)
    k_retune = int(cfg["retune_k"])
    top_k35 = mi_fold_rankings[("independent_2022", "2022")].head(k_retune)["feature"].tolist()
    cats_k35 = [c for c in cats if c in top_k35]
    retune_models = cfg["retune_models"] if profile == "full" else ["lightgbm"]
    n_retune = int(cfg["retune_trials"]) if profile == "full" else 2
    retune_rows = []
    for mname in retune_models:
        candidates = list(ParameterSampler(grid(mname), n_iter=n_retune, random_state=cfg["seed"]))
        best_trial = None
        best_oof_rmsle = float("inf")
        best_params = None
        for t_idx, cand_params in enumerate(candidates):
            temp_params = dict(params_map)
            temp_params[mname] = cand_params
            oof_cand = []
            for part, fold_name, tr, va in train_folds[:-1]:
                top_f = mi_fold_rankings[(part, str(fold_name))].head(k_retune)["feature"].tolist()
                blk = _fit_fold_predictions(
                    X.loc[:, top_f], y, meta, [c for c in cats if c in top_f], [(part, fold_name, tr, va)], [mname], temp_params, ("oof",), cfg["seed"]
                )
                oof_cand.append(blk)
            oof_cat = pd.concat(oof_cand, ignore_index=True)
            rmsle_val = valuation_metrics(oof_cat["actual"], oof_cat["predicted"])["rmsle"]
            retune_rows.append({"model": mname, "trial": t_idx, "oof_rmsle": rmsle_val, "params": json.dumps(cand_params, default=str)})
            if rmsle_val < best_oof_rmsle:
                best_oof_rmsle = rmsle_val
                best_params = cand_params
                best_trial = t_idx
                best_oof_cat = oof_cat
        temp_params = dict(params_map)
        temp_params[mname] = best_params
        v22_retuned = _fit_fold_predictions(
            X.loc[:, top_k35], y, meta, cats_k35, [train_folds[-1]], [mname], temp_params, ("independent_2022",), cfg["seed"]
        )
        for part, src_df in (("oof", best_oof_cat), ("independent_2022", v22_retuned)):
            met = valuation_metrics(src_df["actual"], src_df["predicted"])
            sel_rows.append({
                "selection_method": f"train_mi_topk_retuned_t{best_trial}",
                "k": k_retune,
                "tuned_for_subset": True,
                "partition": part,
                "model": mname,
                "top_features_prefix": "|".join(top_k35[:10]),
                **met,
                "fit_seconds": float(src_df["fit_seconds"].sum()),
            })
    pd.DataFrame(retune_rows).to_csv(rep_dir / "mi_retune_trials.csv", index=False)

    sel_df = pd.DataFrame(sel_rows).sort_values(["partition", "model", "k", "tuned_for_subset"])
    sel_df.to_csv(ROOT / "reports" / "feature_selection.csv", index=False)
    sel_df.to_csv(rep_dir / "feature_selection.csv", index=False)

    summary = {
        "phase": "09",
        "analysis": "A_ablation_and_selection",
        "profile": profile,
        "protected_targets_opened": False,
        "conditions_evaluated": len(conditions),
        "mi_k_grid": k_grid,
        "retuned_k": k_retune,
        "absent_domain_groups": cfg["absent_domain_groups"],
        "peak_working_set_bytes": peak_working_set_bytes(),
    }
    (rep_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        res = run_ablation_and_selection("full")
        print(json.dumps(res, indent=2))
