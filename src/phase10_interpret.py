"""Phase 10 Analysis F: Permutation Importance, Exact SHAP, Feasible PDP/ICE/ALE, CatBoost & Ethics Audit."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import boxcox
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase05_study import development, normalized
from src.phase06_baseline import primary_folds
from src.phase07_benchmark import CANDIDATES
from src.phase07_diagnostics import native_frame
from src.phase07_models import estimator
from src.phase07_tuning import cache_fingerprint, dense, f32, prediction
from src.phase08_ensemble import EnsembleSpec
from src.phase09_ablation import build_feature_groups, load_config as load_p09_cfg, load_phase07_params
from src.phase10_efficiency import load_config
from src.phase10_robustness import recompute_dependent_features

ROOT = Path(__file__).resolve().parents[1]
SUSPICIOUS_TX_ID = "a76deff757ac29d42779cf8e023e6b3c44bdcf4e4b73ae86d61e2ef0f8e2c2d5"


def _map_encoded_columns_to_raw(encoded_names: list[str], raw_cols: list[str], cats: list[str]) -> list[str]:
    """Map ColumnTransformer output columns (numeric__/category__) strictly back to canonical raw feature names."""
    cats_sorted = sorted(cats, key=len, reverse=True)
    raw_set = set(raw_cols)
    mapped = []
    for en in encoded_names:
        if en.startswith("numeric__"):
            base = en[len("numeric__"):]
            mapped.append(base if base in raw_set else en)
        elif en.startswith("category__"):
            rest = en[len("category__"):]
            matched = None
            for c in cats_sorted:
                if rest == c or rest.startswith(c + "_"):
                    matched = c
                    break
            mapped.append(matched if matched is not None else rest)
        else:
            mapped.append(en)
    return mapped


def _rmsle(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.log1p(np.maximum(pred, 0.0)) - np.log1p(np.maximum(actual, 0.0))))))


def compute_feasible_pdp_ice_ale(
    predict_fn,
    X_sample: pd.DataFrame,
    feature: str,
    n_grid: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute PDP, ICE quantiles/samples, and first-order ALE with derived descendant recomputation."""
    vals = pd.to_numeric(X_sample[feature], errors="coerce").dropna().to_numpy(dtype=np.float64)
    grid_vals = np.unique(np.quantile(vals, np.linspace(0.05, 0.95, n_grid)))

    pdp_rows = []
    ice_curves = np.empty((len(X_sample), len(grid_vals)), dtype=np.float64)
    for gi, gval in enumerate(grid_vals):
        Xm = X_sample.copy()
        Xm[feature] = float(gval)
        Xm = recompute_dependent_features(Xm)
        log_pred = np.log1p(np.maximum(predict_fn(Xm), 0.0))
        ice_curves[:, gi] = log_pred
        pdp_rows.append({
            "feature": feature,
            "grid_index": gi,
            "grid_value": float(gval),
            "pdp_mean_log1p": float(np.mean(log_pred)),
            "pdp_median_usd": float(np.expm1(np.median(log_pred))),
            "ice_p10_log1p": float(np.quantile(log_pred, 0.10)),
            "ice_p90_log1p": float(np.quantile(log_pred, 0.90)),
            "ice_centered_sd": float(np.std(log_pred - ice_curves[:, 0])),
        })

    # First-order Accumulated Local Effects (ALE) across observed bins (safe with dependent recompute)
    full_vals = pd.to_numeric(X_sample[feature], errors="coerce")
    valid_mask = full_vals.notna().to_numpy()
    obs_x = full_vals.loc[valid_mask].to_numpy(dtype=np.float64)
    X_obs = X_sample.loc[valid_mask].copy()
    ale_edges = np.unique(np.quantile(obs_x, np.linspace(0.05, 0.95, n_grid)))
    local_effs = []
    mids = []
    for k in range(len(ale_edges) - 1):
        lo, hi = ale_edges[k], ale_edges[k + 1]
        in_bin = (obs_x >= lo) & (obs_x <= hi if k == len(ale_edges) - 2 else obs_x < hi)
        if not in_bin.any():
            local_effs.append(0.0)
        else:
            X_bin = X_obs.loc[in_bin].copy()
            X_lo = X_bin.copy(); X_lo[feature] = float(lo); X_lo = recompute_dependent_features(X_lo)
            X_hi = X_bin.copy(); X_hi[feature] = float(hi); X_hi = recompute_dependent_features(X_hi)
            diff_k = np.log1p(np.maximum(predict_fn(X_hi), 0.0)) - np.log1p(np.maximum(predict_fn(X_lo), 0.0))
            local_effs.append(float(np.mean(diff_k)))
        mids.append(float(0.5 * (lo + hi)))
    ale_cum = np.cumsum(local_effs)
    ale_centered = ale_cum - float(np.mean(ale_cum)) if len(ale_cum) else ale_cum
    ale_df = pd.DataFrame({
        "feature": feature,
        "bin_mid": mids,
        "ale_log1p_centered": ale_centered,
    })

    # Keep 10 sample individual ICE curves
    ice_rows = []
    n_show = min(10, len(X_sample))
    for i in range(n_show):
        c_curve = ice_curves[i] - ice_curves[i, 0]
        for gi, gval in enumerate(grid_vals):
            ice_rows.append({"feature": feature, "sample_row": i, "grid_value": float(gval), "ice_log1p": float(ice_curves[i, gi]), "ice_centered": float(c_curve[gi])})

    pdp_df = pd.DataFrame(pdp_rows)
    if len(ale_df) > 0:
        # Interpolate ALE onto grid points cleanly for aligned comparison
        pdp_df["ale_log1p_centered"] = np.interp(pdp_df["grid_value"].to_numpy(), ale_df["bin_mid"].to_numpy(), ale_df["ale_log1p_centered"].to_numpy())
    else:
        pdp_df["ale_log1p_centered"] = 0.0
    return pdp_df, pd.DataFrame(ice_rows)


def run_interpretability_analysis(profile: str = "full") -> dict[str, Any]:
    """Execute Phase 10 Analysis F permutation importance, SHAP, PDP/ICE/ALE, CatBoost & ethics audit."""
    cfg = load_config()
    p09_cfg = load_p09_cfg()
    rep_dir = ROOT / cfg["reports_dir"]
    fig_dir = ROOT / cfg["figures_dir"]
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_raw, y, meta, cats, folds = development()
    X = normalized(X_raw, cats)
    train_folds = list(primary_folds(folds))
    tr_22, va_22 = train_folds[-1][2:]
    X_22 = X.loc[va_22]
    y_22 = y.loc[va_22].to_numpy(dtype=np.float64)
    all_cols = list(X.columns)
    groups_map = build_feature_groups(all_cols, p09_cfg)
    col_to_group = {c: g for g, mems in groups_map.items() for c in mems}

    fp = cfg["phase07_fingerprint"]
    ens_spec: EnsembleSpec = joblib.load(ROOT / "models" / "nyc" / "phase08" / "selected_ensemble.joblib")
    loaded_cands = {m: joblib.load(CANDIDATES / f"{fp}_{m}.joblib") for m in set(ens_spec.constituents) | {"ridge"}}

    def _predict_top5_all(df_in: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
        cols_p = {m: loaded_cands[m].predict(df_in) for m in ens_spec.constituents}
        bf = pd.DataFrame(cols_p, index=df_in.index)
        return cols_p, ens_spec.predict_from_base(bf)

    # 1. Raw + Dependent-Recompute + Domain-Group Permutation Importance on 2022 Val
    rng = np.random.default_rng(cfg["seed"])
    n_perm = min(int(cfg["perm_importance_sample"]) if profile == "full" else 600, len(X_22))
    n_rep = int(cfg["perm_importance_repeats"]) if profile == "full" else 2
    p_idx = np.sort(rng.choice(len(X_22), size=n_perm, replace=False))
    X_perm = X_22.iloc[p_idx].copy()
    y_perm = y_22[p_idx]

    base_top5_p, base_ens_p = _predict_top5_all(X_perm)
    base_ridge_p = loaded_cands["ridge"].predict(X_perm)
    base_rmsles = {**{m: _rmsle(y_perm, v) for m, v in base_top5_p.items()}, "huber_log_stack_top5": _rmsle(y_perm, base_ens_p), "ridge": _rmsle(y_perm, base_ridge_p)}

    parent_set = {"bldgarea", "lotarea", "unitsres", "numfloors"}
    imp_rows = []
    # Raw single features (+ parent-with-descendants recompute note)
    for col in all_cols:
        deltas = {m: [] for m in base_rmsles}
        deltas_recomp = {m: [] for m in base_rmsles} if col in parent_set else None
        for r in range(n_rep):
            perm_vals = rng.permutation(X_perm[col].to_numpy())
            Xp = X_perm.copy()
            Xp[col] = perm_vals
            c_p, e_p = _predict_top5_all(Xp)
            r_p = loaded_cands["ridge"].predict(Xp)
            for m, pv in (*c_p.items(), ("huber_log_stack_top5", e_p), ("ridge", r_p)):
                deltas[m].append(_rmsle(y_perm, pv) - base_rmsles[m])
            if deltas_recomp is not None:
                Xp_rc = recompute_dependent_features(Xp)
                c_pr, e_pr = _predict_top5_all(Xp_rc)
                r_pr = loaded_cands["ridge"].predict(Xp_rc)
                for m, pv in (*c_pr.items(), ("huber_log_stack_top5", e_pr), ("ridge", r_pr)):
                    deltas_recomp[m].append(_rmsle(y_perm, pv) - base_rmsles[m])
        for m in base_rmsles:
            imp_rows.append({
                "scope": "single_raw",
                "feature_or_group": col,
                "domain_group": col_to_group[col],
                "model": m,
                "n_rows": n_perm,
                "repeats": n_rep,
                "mean_delta_rmsle": float(np.mean(deltas[m])),
                "sd_delta_rmsle": float(np.std(deltas[m])),
            })
            if deltas_recomp is not None:
                imp_rows.append({
                    "scope": "parent_with_descendants_recomputed",
                    "feature_or_group": col,
                    "domain_group": col_to_group[col],
                    "model": m,
                    "n_rows": n_perm,
                    "repeats": n_rep,
                    "mean_delta_rmsle": float(np.mean(deltas_recomp[m])),
                    "sd_delta_rmsle": float(np.std(deltas_recomp[m])),
                })

    # Domain-group joint block permutation (with descendant cascade for size/structure)
    for gname, gcols in groups_map.items():
        deltas_g = {m: [] for m in base_rmsles}
        for r in range(n_rep):
            row_perm = rng.permutation(len(X_perm))
            Xg = X_perm.copy()
            for col in gcols:
                Xg[col] = X_perm[col].to_numpy()[row_perm]
            Xg = recompute_dependent_features(Xg)
            c_g, e_g = _predict_top5_all(Xg)
            r_g = loaded_cands["ridge"].predict(Xg)
            for m, pv in (*c_g.items(), ("huber_log_stack_top5", e_g), ("ridge", r_g)):
                deltas_g[m].append(_rmsle(y_perm, pv) - base_rmsles[m])
        for m in base_rmsles:
            imp_rows.append({
                "scope": "domain_group_block",
                "feature_or_group": gname,
                "domain_group": gname,
                "model": m,
                "n_rows": n_perm,
                "repeats": n_rep,
                "mean_delta_rmsle": float(np.mean(deltas_g[m])),
                "sd_delta_rmsle": float(np.std(deltas_g[m])),
            })

    imp_df = pd.DataFrame(imp_rows).sort_values(["scope", "model", "mean_delta_rmsle"], ascending=[True, True, False])
    imp_df.to_csv(ROOT / "reports" / "importance.csv", index=False)
    imp_df.to_csv(rep_dir / "importance.csv", index=False)

    # 2. Exact SHAP Analysis (TreeExplainer on Base Boosters + LinearExplainer + Meta-Level + End-to-End PermutationExplainer)
    n_tshap = min(int(cfg["tree_shap_sample"]) if profile == "full" else 200, len(X_22))
    t_idx = np.sort(rng.choice(len(X_22), size=n_tshap, replace=False))
    X_tshap = X_22.iloc[t_idx]

    shap_global_rows = []
    add_check_rows = []
    for mname in ("gbm", "xgboost", "lightgbm", "catboost", "ridge"):
        cand = loaded_cands[mname]
        mat = f32(cand.preprocessor.transform(X_tshap))
        enc_names = list(cand.preprocessor.get_feature_names_out())
        raw_mapped = _map_encoded_columns_to_raw(enc_names, all_cols, cats)
        if mname == "ridge":
            # LinearExplainer on training distribution sample for fast exactness
            bg_mat = dense(f32(cand.preprocessor.transform(X.loc[tr_22[:500]])))
            exp = shap.LinearExplainer(cand.model, bg_mat)
            sv = exp.shap_values(dense(mat))
            ev = float(exp.expected_value)
        else:
            exp = shap.TreeExplainer(cand.model)
            sv = exp.shap_values(dense(mat), check_additivity=True)
            ev = float(np.asarray(exp.expected_value).reshape(-1)[0])
        raw_pred = cand.model.predict(mat)
        max_err = float(np.max(np.abs(ev + sv.sum(axis=1) - raw_pred)))
        add_check_rows.append({
            "stage": "base_boxcox_model",
            "model": mname,
            "space": "boxcox_target",
            "n_rows": n_tshap,
            "expected_value": ev,
            "max_abs_additivity_error": max_err,
            "passed_1e_4": bool(max_err < 1e-4),
        })
        # Aggregate OHE dummy SHAP values back cleanly to the 59 canonical features
        sv_df = pd.DataFrame(sv, columns=raw_mapped)
        grouped_sv = sv_df.T.groupby(level=0).sum().T
        mean_abs = grouped_sv.abs().mean(axis=0)
        mean_signed = grouped_sv.mean(axis=0)
        for feat in all_cols:
            shap_global_rows.append({
                "model": mname,
                "space": "boxcox_base",
                "feature": feat,
                "domain_group": col_to_group[feat],
                "mean_abs_shap": float(mean_abs.get(feat, 0.0)),
                "mean_signed_shap": float(mean_signed.get(feat, 0.0)),
            })

    # Stage 2a: Exact Meta-Stacker Linear SHAP on log1p(yhat_ens) over all 22,393 val rows
    base_22_df = pd.DataFrame({m: loaded_cands[m].predict(X_22) for m in ens_spec.constituents}, index=X_22.index)
    Z_22 = np.log1p(np.maximum(base_22_df.to_numpy(dtype=np.float64), 0.0))
    ens_22_usd = ens_spec.predict_from_base(base_22_df)
    ens_22_log = np.log1p(np.maximum(ens_22_usd, 0.0))
    hub_coefs = np.asarray(ens_spec.estimator.coef_, dtype=np.float64)
    hub_int = float(ens_spec.estimator.intercept_)
    z_means = np.mean(Z_22, axis=0)
    meta_ev = float(hub_int + np.dot(hub_coefs, z_means))
    meta_phi = (Z_22 - z_means) * hub_coefs
    meta_max_err = float(np.max(np.abs(meta_ev + meta_phi.sum(axis=1) - ens_22_log)))
    add_check_rows.append({
        "stage": "served_stacker_constituent_shap",
        "model": "huber_log_stack_top5",
        "space": "log1p_usd",
        "n_rows": len(X_22),
        "expected_value": meta_ev,
        "max_abs_additivity_error": meta_max_err,
        "passed_1e_4": bool(meta_max_err < 1e-4),
    })

    # Stage 2b: End-to-end exact raw-feature SHAP via PermutationExplainer directly on served log1p(huber_log_stack_top5)
    n_e2e = min(int(cfg["end2end_shap_sample"]) if profile == "full" else 20, len(X_22))
    # Include suspicious row a76deff..., hardest luxury & low-price examples alongside seeded random validation rows
    priority_ids = [i for i in [SUSPICIOUS_TX_ID] if i in X_22.index]
    other_ids = [i for i in rng.choice(X_22.index.to_numpy(), size=max(0, n_e2e - len(priority_ids)), replace=False)]
    eval_ids = priority_ids + other_ids
    bg_ids = list(rng.choice(X.loc[tr_22].index.to_numpy(), size=20, replace=False))

    cat_set = set(cats)
    cat_levels: dict[str, list[Any]] = {}
    X_bg_raw = X.loc[bg_ids, all_cols]
    X_ev_raw = X_22.loc[eval_ids, all_cols]
    bg_arr = np.empty((len(bg_ids), len(all_cols)), dtype=np.float64)
    eval_arr = np.empty((len(eval_ids), len(all_cols)), dtype=np.float64)
    for j, c in enumerate(all_cols):
        if c in cat_set:
            levels: list[Any] = []
            seen: dict[tuple[Any, ...], float] = {}
            for v in X_bg_raw[c].tolist() + X_ev_raw[c].tolist():
                key = ("__NAN__",) if pd.isna(v) else ("VAL", v)
                if key not in seen:
                    seen[key] = float(len(levels))
                    levels.append(np.nan if pd.isna(v) else v)
            cat_levels[c] = levels
            bg_arr[:, j] = [seen[("__NAN__",) if pd.isna(v) else ("VAL", v)] for v in X_bg_raw[c].tolist()]
            eval_arr[:, j] = [seen[("__NAN__",) if pd.isna(v) else ("VAL", v)] for v in X_ev_raw[c].tolist()]
        else:
            bg_arr[:, j] = pd.to_numeric(X_bg_raw[c], errors="coerce").to_numpy(dtype=np.float64)
            eval_arr[:, j] = pd.to_numeric(X_ev_raw[c], errors="coerce").to_numpy(dtype=np.float64)

    def _ens_log_from_array(arr: np.ndarray) -> np.ndarray:
        cols_decoded: dict[str, Any] = {}
        for j, c in enumerate(all_cols):
            if c in cat_set:
                lv = cat_levels[c]
                codes = np.asarray(arr[:, j], dtype=np.float64)
                cols_decoded[c] = pd.Series(
                    [np.nan if np.isnan(code) else lv[int(round(code))] for code in codes],
                    dtype=object,
                )
            else:
                cols_decoded[c] = np.asarray(arr[:, j], dtype=np.float64)
        df_tmp = pd.DataFrame(cols_decoded)
        _, pred_usd = _predict_top5_all(df_tmp)
        return np.log1p(np.maximum(pred_usd, 0.0))

    perm_exp = shap.PermutationExplainer(_ens_log_from_array, bg_arr, seed=cfg["seed"])
    e2e_sv_obj = perm_exp(eval_arr, max_evals=2 * len(all_cols) + 1)
    e2e_phi = np.asarray(e2e_sv_obj.values, dtype=np.float64)
    e2e_base = np.asarray(e2e_sv_obj.base_values, dtype=np.float64).reshape(-1)
    direct_log_y = _ens_log_from_array(eval_arr)
    e2e_max_err = float(np.max(np.abs(e2e_base + e2e_phi.sum(axis=1) - direct_log_y)))

    add_check_rows.append({
        "stage": "end_to_end_raw_feature_shap",
        "model": "huber_log_stack_top5",
        "space": "log1p_usd",
        "n_rows": len(eval_ids),
        "expected_value": float(e2e_base[0]),
        "max_abs_additivity_error": e2e_max_err,
        "passed_1e_4": bool(e2e_max_err < 1e-4),
    })

    for j, feat in enumerate(all_cols):
        shap_global_rows.append({
            "model": "huber_log_stack_top5",
            "space": "log1p_usd",
            "feature": feat,
            "domain_group": col_to_group[feat],
            "mean_abs_shap": float(np.mean(np.abs(e2e_phi[:, j]))),
            "mean_signed_shap": float(np.mean(e2e_phi[:, j])),
        })

    # Local case breakdown with BOTH exact additive log1p SHAP & multiplicative exp(phi) factor
    local_rows = []
    ens_all_series = pd.Series(ens_22_usd, index=X_22.index)
    for row_i, tx_id in enumerate(eval_ids[:min(12, len(eval_ids))]):
        abs_order = np.argsort(np.abs(e2e_phi[row_i]))[::-1][:10]
        base_log = float(e2e_base[row_i])
        pred_log = float(direct_log_y[row_i])
        for rank_k, j in enumerate(abs_order, 1):
            phi = float(e2e_phi[row_i, j])
            local_rows.append({
                "transaction_id": str(tx_id),
                "property_hash": str(meta.loc[tx_id, "property_hash"]),
                "borough_name": str(meta.loc[tx_id, "borough_name"]),
                "actual_usd": float(y.loc[tx_id]),
                "predicted_usd": float(ens_all_series.loc[tx_id]),
                "base_expected_log1p": base_log,
                "pred_log1p": pred_log,
                "feature_rank": rank_k,
                "feature": all_cols[j],
                "feature_value": str(X_22.loc[tx_id, all_cols[j]]),
                "shap_log1p": phi,
                "multiplicative_price_factor": float(np.exp(phi)),
            })

    shap_global_df = pd.DataFrame(shap_global_rows).sort_values(["model", "mean_abs_shap"], ascending=[True, False])
    shap_global_df.to_csv(rep_dir / "shap_global.csv", index=False)
    pd.DataFrame(local_rows).to_csv(rep_dir / "shap_local_cases.csv", index=False)
    pd.DataFrame(add_check_rows).to_csv(rep_dir / "shap_stacker_additivity.csv", index=False)

    # 3. Feasible PDP / ICE / Centered ALE with Dependent Descendant Recompute
    n_pdp = min(int(cfg["pdp_sample"]) if profile == "full" else 150, len(X_22))
    pdp_idx = np.sort(rng.choice(len(X_22), size=n_pdp, replace=False))
    X_pdp = X_22.iloc[pdp_idx].copy()
    n_grid = int(cfg["pdp_grid_points"]) if profile == "full" else 8

    def _ens_pred_only(df_in: pd.DataFrame) -> np.ndarray:
        _, e = _predict_top5_all(df_in)
        return e

    pdp_all = []
    ice_all = []
    for feat in cfg["pdp_features"]:
        for mname, fn in [("huber_log_stack_top5", _ens_pred_only), ("gbm", loaded_cands["gbm"].predict), ("ridge", loaded_cands["ridge"].predict)]:
            pdf, idf = compute_feasible_pdp_ice_ale(fn, X_pdp, feat, n_grid=n_grid)
            pdf["model"] = mname
            pdp_all.append(pdf)
            if mname == "huber_log_stack_top5":
                ice_all.append(idf)
    pdp_df = pd.concat(pdp_all, ignore_index=True)
    pdp_df.to_csv(rep_dir / "pdp_ice_ale.csv", index=False)
    ice_df = pd.concat(ice_all, ignore_index=True)
    ice_df.to_csv(rep_dir / "ice_sample_curves.csv", index=False)

    # 4. CatBoost Native-Categorical vs One-Hot Interpretability & Speed Audit
    cb_params = load_phase07_params()["catboost"]
    y_tr = y.loc[tr_22].to_numpy(dtype=np.float64)
    lbl_tr, pwr_tr = boxcox(y_tr)
    cap_tr = float(y_tr.max())
    X_nat_tr = native_frame(X.loc[tr_22], cats)
    X_nat_22 = native_frame(X_22, cats)
    cb_nat = estimator("catboost", dict(cb_params), seed=cfg["seed"], native_fields=cats)
    t0 = perf_counter(); cb_nat.fit(X_nat_tr, lbl_tr); nat_fit_s = perf_counter() - t0
    t1 = perf_counter(); nat_pred_22 = prediction(cb_nat, X_nat_22, pwr_tr, cap_tr); nat_inf_s = perf_counter() - t1
    met_nat = valuation_metrics(y_22, nat_pred_22)
    met_oh = valuation_metrics(y_22, loaded_cands["catboost"].predict(X_22))
    # Native top feature importance vs aggregated OHE importance
    nat_imp = dict(zip(all_cols, cb_nat.get_feature_importance()))
    top_nat = sorted(nat_imp.items(), key=lambda kv: kv[1], reverse=True)[:5]
    cb_fit_ref = np.nan
    cb_inf_ref = np.nan
    eff_path = ROOT / "reports" / "efficiency.csv"
    if eff_path.exists():
        eff_df_ref = pd.read_csv(eff_path)
        cb_row = eff_df_ref[eff_df_ref["model"] == "catboost"]
        if len(cb_row) > 0:
            cb_fit_ref = float(cb_row["train_fit_seconds"].iloc[0])
            cb_inf_ref = float(cb_row["batch_22393_ms"].iloc[0]) / 1000.0
    pd.DataFrame([
        {"encoding": "onehot_phase07", "val22_rmsle": met_oh["rmsle"], "val22_mae": met_oh["mae"], "val22_r2": met_oh["r2"], "fit_seconds": cb_fit_ref, "inf_22393_seconds": cb_inf_ref, "top5_features": ";".join(f"{r['feature']}:{r['mean_abs_shap']:.3f}" for _, r in shap_global_df[shap_global_df['model']=='catboost'].head(5).iterrows())},
        {"encoding": "native_categoricals", "val22_rmsle": met_nat["rmsle"], "val22_mae": met_nat["mae"], "val22_r2": met_nat["r2"], "fit_seconds": nat_fit_s, "inf_22393_seconds": nat_inf_s, "top5_features": ";".join(f"{k}:{v:.2f}" for k, v in top_nat)},
    ]).to_csv(rep_dir / "catboost_native_vs_onehot.csv", index=False)

    # 5. Socioeconomic Proxy & Error Equity Ethics Audit across Tract Rent & Owner Cost Quartiles
    eth_rows = []
    eth_df_base = pd.DataFrame({
        "actual": y_22,
        "huber_log_stack_top5": ens_22_usd,
        "gbm": base_22_df["gbm"].to_numpy(),
        "ridge": loaded_cands["ridge"].predict(X_22),
        "tract_median_gross_rent": pd.to_numeric(X_22["tract_median_gross_rent"], errors="coerce").to_numpy(),
        "tract_median_owner_cost": pd.to_numeric(X_22["tract_median_owner_cost"], errors="coerce").to_numpy(),
    }, index=X_22.index)
    for proxy_col in ("tract_median_gross_rent", "tract_median_owner_cost"):
        q_lbl = pd.qcut(eth_df_base[proxy_col], q=4, labels=["Q1_lowest", "Q2", "Q3", "Q4_highest"], duplicates="drop")
        for qval, grp in eth_df_base.groupby(q_lbl, observed=True):
            for mname in ("huber_log_stack_top5", "gbm", "ridge"):
                met = valuation_metrics(grp["actual"], grp[mname])
                eth_rows.append({"proxy_feature": proxy_col, "quartile": str(qval), "model": mname, **met})
    pd.DataFrame(eth_rows).to_csv(rep_dir / "socioeconomic_ethics_audit.csv", index=False)

    # Generate Interpretability Figures
    # Fig 1: Ensemble Permutation Importance & End-to-End SHAP Summary
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    top_perm = imp_df[(imp_df["scope"] == "single_raw") & (imp_df["model"] == "huber_log_stack_top5")].head(15).iloc[::-1]
    axes[0].barh(top_perm["feature_or_group"], top_perm["mean_delta_rmsle"], xerr=top_perm["sd_delta_rmsle"], color="teal", alpha=0.8)
    axes[0].set_title("Top 15 Permutation Importance (huber_log_stack_top5, 2022)")
    axes[0].set_xlabel("Mean ΔRMSLE when Permuted")

    top_shap = shap_global_df[shap_global_df["model"] == "huber_log_stack_top5"].head(15).iloc[::-1]
    axes[1].barh(top_shap["feature"], top_shap["mean_abs_shap"], color="darkorange", alpha=0.8)
    axes[1].set_title("Top 15 Exact End-to-End SHAP (log1p USD, n=" + str(len(eval_ids)) + ")")
    axes[1].set_xlabel("Mean |SHAP| on log1p(Predicted USD)")
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_summary_ensemble.png", dpi=140)
    plt.close(fig)

    # Fig 2: PDP + Centered ALE Grid with Dependent Feature Recompute
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    for ax, feat in zip(axes.flat, cfg["pdp_features"]):
        sub_p = pdp_df[pdp_df["feature"] == feat]
        for mname, col_c in [("huber_log_stack_top5", "darkgreen"), ("gbm", "steelblue"), ("ridge", "darkorange")]:
            b = sub_p[sub_p["model"] == mname].sort_values("grid_value")
            # Center PDP around mean for shape overlay cleanly
            y_c = b["pdp_mean_log1p"] - b["pdp_mean_log1p"].mean()
            ax.plot(b["grid_value"], y_c, marker="o", linewidth=1.8, color=col_c, label=f"{mname} PDP (centered)")
        b_ale = sub_p[sub_p["model"] == "huber_log_stack_top5"].sort_values("grid_value")
        ax.plot(b_ale["grid_value"], b_ale["ale_log1p_centered"], "k--", linewidth=1.6, label="Stacker ALE (1st-order)")
        ax.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax.set_title(f"Feasible Response Curve: {feat} (+Dependent Recompute)")
        ax.set_xlabel(feat)
        ax.set_ylabel("Centered log1p(Predicted USD)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "pdp_ice_ale.png", dpi=140)
    plt.close(fig)

    summary = {
        "phase": "10",
        "analysis": "F_interpretability_and_xai",
        "profile": profile,
        "protected_targets_opened": False,
        "perm_sample_rows": n_perm,
        "tree_shap_rows": n_tshap,
        "end2end_shap_rows": len(eval_ids),
        "e2e_shap_max_additivity_error": e2e_max_err,
        "meta_shap_max_additivity_error": meta_max_err,
        "peak_working_set_bytes": peak_working_set_bytes(),
    }
    (rep_dir / "interpret_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        print(json.dumps(run_interpretability_analysis("full"), indent=2))
