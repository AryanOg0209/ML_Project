"""Phase 10 Analysis D: Perturbation Robustness, Derived Recompute, Shift & Heuristic OOD Screening."""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import boxcox
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase05_study import development, normalized
from src.phase06_baseline import primary_folds
from src.phase07_benchmark import CANDIDATES
from src.phase07_models import estimator
from src.phase07_tuning import cache_fingerprint, prediction, transform_design
from src.phase08_ensemble import EnsembleSpec, load_benchmark_matrices, load_config as load_p08_cfg
from src.phase09_ablation import build_feature_groups, load_config as load_p09_cfg, load_phase07_params
from src.phase10_efficiency import load_config

ROOT = Path(__file__).resolve().parents[1]
VALID_BOROUGHS = frozenset({"bronx", "brooklyn", "manhattan", "queens", "staten_island"})
VALID_MONTHS = frozenset({str(m) for m in range(1, 13)})


def recompute_dependent_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Deterministically recompute engineered density ratios from possibly perturbed parent columns."""
    out = frame.copy()
    if {"bldgarea", "unitsres"}.issubset(out.columns):
        ba = pd.to_numeric(out["bldgarea"], errors="coerce")
        ur = pd.to_numeric(out["unitsres"], errors="coerce")
        valid = ba.notna() & ur.notna() & (ur > 0) & (ba > 0)
        if "building_area_per_unit" in out.columns:
            out["building_area_per_unit"] = np.where(valid, ba / ur, np.nan)
    if {"lotarea", "unitsres"}.issubset(out.columns):
        la = pd.to_numeric(out["lotarea"], errors="coerce")
        ur = pd.to_numeric(out["unitsres"], errors="coerce")
        valid = la.notna() & ur.notna() & (ur > 0) & (la > 0)
        if "land_area_per_unit" in out.columns:
            out["land_area_per_unit"] = np.where(valid, la / ur, np.nan)
    if {"bldgarea", "numfloors"}.issubset(out.columns):
        ba = pd.to_numeric(out["bldgarea"], errors="coerce")
        nf = pd.to_numeric(out["numfloors"], errors="coerce")
        valid = ba.notna() & nf.notna() & (nf > 0) & (ba > 0)
        if "building_area_per_floor" in out.columns:
            out["building_area_per_floor"] = np.where(valid, ba / nf, np.nan)
    return out


@dataclass
class OODDetector:
    """Domain-constraint & OOF disagreement OOD screener calibrated strictly on development history."""

    numeric_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    known_categories: dict[str, set[str]] = field(default_factory=dict)
    boost4_spread_p95: float = 0.0
    missing_threshold: int = 5
    checked_numerics: tuple[str, ...] = ("bldgarea", "lotarea", "lotfront", "lotdepth", "yearbuilt", "unitsres")
    checked_cats: tuple[str, ...] = ("bldgclass", "zonedist1", "landuse", "proxcode")

    def fit(
        self,
        X_train: pd.DataFrame,
        oof_boost4_preds: pd.DataFrame | None = None,
    ) -> "OODDetector":
        """Fit covariate bounds, category vocabularies & disagreement threshold without future targets."""
        for col in self.checked_numerics:
            if col in X_train.columns:
                vals = pd.to_numeric(X_train[col], errors="coerce").dropna()
                if not vals.empty:
                    self.numeric_bounds[col] = (float(vals.min()), float(vals.max()))
        for col in self.checked_cats:
            if col in X_train.columns:
                self.known_categories[col] = set(X_train[col].dropna().astype(str).unique())
        if oof_boost4_preds is not None and not oof_boost4_preds.empty:
            spread = np.std(np.log1p(np.maximum(oof_boost4_preds.to_numpy(dtype=np.float64), 0.0)), axis=1)
            self.boost4_spread_p95 = float(np.quantile(spread, 0.95))
        return self

    def evaluate(
        self,
        X_query: pd.DataFrame,
        meta_query: pd.DataFrame | None = None,
        boost4_preds: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute explicit rule flags and composite heuristic OOD warning."""
        n = len(X_query)
        reasons = pd.DataFrame(index=X_query.index)

        # 1. Contract / geography sanity
        bad_contract = np.zeros(n, dtype=bool)
        if meta_query is not None and "borough_name" in meta_query.columns:
            bad_contract |= ~meta_query["borough_name"].astype(str).str.lower().isin(VALID_BOROUGHS).to_numpy()
        if "valuation_month" in X_query.columns:
            mvals = X_query["valuation_month"].astype(str).str.replace(".0", "", regex=False)
            bad_contract |= ~mvals.isin(VALID_MONTHS).to_numpy()
        if {"latitude", "longitude"}.issubset(X_query.columns):
            lat = pd.to_numeric(X_query["latitude"], errors="coerce")
            lon = pd.to_numeric(X_query["longitude"], errors="coerce")
            bad_contract |= (lat.notna() & ~lat.between(40.48, 40.95)).to_numpy()
            bad_contract |= (lon.notna() & ~lon.between(-74.30, -73.65)).to_numpy()
        reasons["flag_unsupported_contract"] = bad_contract

        # 2. Impossible geometry / units (catches negative areas, units<=0, or lotfront*lotdepth/lotarea > 5 or < 0.2 like 9170.17)
        bad_geom = np.zeros(n, dtype=bool)
        for pos_col in ("lotarea", "bldgarea", "unitsres"):
            if pos_col in X_query.columns:
                v = pd.to_numeric(X_query[pos_col], errors="coerce")
                bad_geom |= (v.notna() & (v <= 0)).to_numpy()
        if {"lotfront", "lotdepth", "lotarea"}.issubset(X_query.columns):
            lf = pd.to_numeric(X_query["lotfront"], errors="coerce")
            ld = pd.to_numeric(X_query["lotdepth"], errors="coerce")
            la = pd.to_numeric(X_query["lotarea"], errors="coerce")
            valid_l = lf.notna() & ld.notna() & la.notna() & (la > 0)
            l_ratio = np.where(valid_l, (lf * ld) / np.where(la > 0, la, 1.0), np.nan)
            bad_geom |= valid_l.to_numpy() & ((l_ratio > 5.0) | (l_ratio < 0.2))
        reasons["flag_impossible_geometry"] = bad_geom

        # 3. Unseen vocabulary categories
        unseen_cat = np.zeros(n, dtype=bool)
        for col, vocab in self.known_categories.items():
            if col in X_query.columns and vocab:
                s = X_query[col]
                present = s.notna() & (s.astype(str) != "__MISSING__")
                unseen_cat |= (present & ~s.astype(str).isin(vocab)).to_numpy()
        reasons["flag_unseen_category"] = unseen_cat

        # 4. Out-of-train numeric range extrapolation
        extrap = np.zeros(n, dtype=bool)
        for col, (lo, hi) in self.numeric_bounds.items():
            if col in X_query.columns:
                v = pd.to_numeric(X_query[col], errors="coerce")
                extrap |= (v.notna() & ((v < lo) | (v > hi))).to_numpy()
        reasons["flag_range_extrapolation"] = extrap

        # 5. Missingness burden
        miss_cnt = X_query.isna().sum(axis=1).to_numpy()
        reasons["flag_high_missingness"] = miss_cnt >= self.missing_threshold

        # 6. Ensemble disagreement (when boost4 predictions are provided)
        if boost4_preds is not None and not boost4_preds.empty and self.boost4_spread_p95 > 0.0:
            spread = np.std(np.log1p(np.maximum(boost4_preds.to_numpy(dtype=np.float64), 0.0)), axis=1)
            reasons["boost4_log_spread"] = spread
            reasons["flag_high_disagreement"] = spread > self.boost4_spread_p95
        else:
            reasons["boost4_log_spread"] = np.nan
            reasons["flag_high_disagreement"] = False

        flag_cols = [c for c in reasons.columns if c.startswith("flag_")]
        reasons["ood_flag_count"] = reasons[flag_cols].sum(axis=1).astype(int)
        reasons["is_ood_warned"] = reasons["ood_flag_count"] > 0
        return reasons


def apply_perturbation(
    X_base: pd.DataFrame,
    kind: str,
    level: float | str,
    cats: list[str],
    seed: int = 42,
    groups_map: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Create a deterministically perturbed DataFrame and recompute derived features."""
    rng = np.random.default_rng(seed)
    Xp = X_base.copy()
    cols = list(Xp.columns)

    if kind == "clean":
        return Xp

    if kind == "random_missingness":
        rate = float(level)
        # Mask raw input columns uniformly (not derived outputs directly; recompute handles derived propagation)
        raw_cols = [c for c in cols if c not in {"building_area_per_unit", "land_area_per_unit", "building_area_per_floor"}]
        mask = rng.random((len(Xp), len(raw_cols))) < rate
        for j, col in enumerate(raw_cols):
            if mask[:, j].any():
                if col in cats:
                    Xp.loc[mask[:, j], col] = "__MISSING__"
                else:
                    Xp.loc[mask[:, j], col] = np.nan
        return recompute_dependent_features(Xp)

    if kind == "numeric_noise":
        sigma = float(level)
        raw_nums = [
            c for c in cols
            if c not in cats and c not in {"building_area_per_unit", "land_area_per_unit", "building_area_per_floor"}
        ]
        for col in raw_nums:
            vals = pd.to_numeric(Xp[col], errors="coerce")
            valid = vals.notna().to_numpy()
            if not valid.any():
                continue
            eps = rng.normal(0.0, sigma, size=int(valid.sum()))
            new_vals = vals.to_numpy(dtype=np.float64).copy()
            if col in {"latitude", "longitude"}:
                # Spatial coordinate jitter scaled realistically to std * sigma (not % of -73.9!)
                std_coord = float(np.std(new_vals[valid]))
                new_vals[valid] = new_vals[valid] + eps * std_coord
            elif col == "yearbuilt":
                new_vals[valid] = np.clip(np.round(new_vals[valid] + eps * 15.0), 1750.0, 2022.0)
            else:
                new_vals[valid] = np.maximum(new_vals[valid] * (1.0 + eps), 1e-3 if col in {"lotarea", "bldgarea", "unitsres", "numfloors"} else 0.0)
            Xp[col] = new_vals
        return recompute_dependent_features(Xp)

    if kind == "group_missingness":
        target = str(level)
        gmap = groups_map or build_feature_groups(cols, load_p09_cfg())
        drop_cols = list(gmap[target])
        for col in drop_cols:
            if col in cats:
                Xp[col] = "__MISSING__"
            else:
                Xp[col] = np.nan
        return recompute_dependent_features(Xp)

    if kind == "single_key_missing":
        for col in str(level).split("+"):
            if col in Xp.columns:
                Xp[col] = "__MISSING__" if col in cats else np.nan
        return recompute_dependent_features(Xp)

    if kind == "unseen_categories":
        for col, tok in [("bldgclass", "Z9_UNSEEN"), ("zonedist1", "R99_UNSEEN"), ("special_zoning_district", "UNKNOWN_SD")]:
            if col in Xp.columns:
                Xp[col] = tok
        return Xp

    raise ValueError(f"Unknown perturbation kind: {kind}")


def run_robustness_and_ood(profile: str = "full") -> dict[str, Any]:
    """Execute Phase 10 Analysis D robustness perturbations, geo shifts & OOD validation."""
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
    groups_map = build_feature_groups(list(X.columns), p09_cfg)

    fp = cfg["phase07_fingerprint"]
    ens_spec: EnsembleSpec = joblib.load(ROOT / "models" / "nyc" / "phase08" / "selected_ensemble.joblib")
    loaded_cands = {m: joblib.load(CANDIDATES / f"{fp}_{m}.joblib") for m in set(ens_spec.constituents) | {"ridge"}}

    def _predict_model(mname: str, df_in: pd.DataFrame) -> np.ndarray:
        if mname == "huber_log_stack_top5":
            bf = pd.DataFrame({m: loaded_cands[m].predict(df_in) for m in ens_spec.constituents}, index=df_in.index)
            return ens_spec.predict_from_base(bf)
        return loaded_cands[mname].predict(df_in)

    models_eval = cfg["robustness_models"] if profile == "full" else ["huber_log_stack_top5", "gbm", "ridge"]
    experiments: list[tuple[str, str]] = [("clean", "none")]
    for r in (cfg["missing_rates"] if profile == "full" else [0.1, 0.3]):
        experiments.append(("random_missingness", str(r)))
    for s in (cfg["noise_rates"] if profile == "full" else [0.1, 0.2]):
        experiments.append(("numeric_noise", str(s)))
    for grp in ("acs_tract_context", "zoning", "location_coords", "size_and_units"):
        experiments.append(("group_missingness", grp))
    for kspec in ("bldgarea", "lotarea", "yearbuilt", "latitude+longitude"):
        experiments.append(("single_key_missing", kspec))
    experiments.append(("unseen_categories", "Z9_R99_UNKNOWN"))

    # Baseline clean metrics
    clean_preds = {m: _predict_model(m, X_22) for m in models_eval}
    clean_metrics = {m: valuation_metrics(y_22, clean_preds[m]) for m in models_eval}

    rob_rows = []
    for kind, level in experiments:
        Xp = apply_perturbation(X_22, kind, level, cats, seed=cfg["seed"], groups_map=groups_map)
        for m in models_eval:
            preds = clean_preds[m] if kind == "clean" else _predict_model(m, Xp)
            met = valuation_metrics(y_22, preds)
            rob_rows.append({
                "perturbation_kind": kind,
                "perturbation_level": level,
                "model": m,
                **met,
                "clean_rmsle": clean_metrics[m]["rmsle"],
                "delta_rmsle": float(met["rmsle"] - clean_metrics[m]["rmsle"]),
                "delta_mae": float(met["mae"] - clean_metrics[m]["mae"]),
                "delta_r2": float(met["r2"] - clean_metrics[m]["r2"]),
            })
        del Xp
    rob_df = pd.DataFrame(rob_rows).sort_values(["perturbation_kind", "perturbation_level", "rmsle"])
    rob_df.to_csv(ROOT / "reports" / "robustness.csv", index=False)
    rob_df.to_csv(rep_dir / "robustness.csv", index=False)

    # Geographic generalization summary (consolidating Phase 04 future_unseen_borough & leave_borough_out + CatBoost)
    p07_val_sum = pd.read_csv(ROOT / "reports" / "phase07" / "validation_summary.csv")
    geo_base = p07_val_sum[p07_val_sum["scheme"].isin(["future_unseen_borough", "leave_borough_out", "spatial_block_groupkfold"])].copy()
    if profile == "full":
        cb_params = load_phase07_params()["catboost"]
        cb_geo_rows = []
        for sch in ("future_unseen_borough", "leave_borough_out"):
            sub_f = folds[folds["scheme"] == sch]
            for fld, grp in sub_f.groupby("fold"):
                tr_g = grp.loc[grp["assignment"] == "train", "transaction_id"].tolist()
                va_g = grp.loc[grp["assignment"] == "validation", "transaction_id"].tolist()
                y_trg = y.loc[tr_g].to_numpy(dtype=np.float64)
                lbl, pwr = boxcox(y_trg)
                cap_g = float(y_trg.max())
                _, ag, bg = transform_design(X, cats, tr_g, va_g)
                est_cb = estimator("catboost", dict(cb_params), seed=cfg["seed"]).fit(ag, lbl)
                pred_cb = prediction(est_cb, bg, pwr, cap_g)
                met_cb = valuation_metrics(y.loc[va_g], pred_cb)
                cb_geo_rows.append({"scheme": sch, "fold": str(fld), "model": "catboost", "training_rows": len(tr_g), "rows": len(va_g), "rmsle": met_cb["rmsle"], "rmse": met_cb["rmse"], "mae": met_cb["mae"], "fit_seconds": np.nan})
                del est_cb, ag, bg
        geo_df = pd.concat([geo_base, pd.DataFrame(cb_geo_rows)], ignore_index=True)
    else:
        geo_df = geo_base
    geo_df.to_csv(rep_dir / "geographic_shift_summary.csv", index=False)

    # Heuristic OOD Detector calibration on train/OOF -> evaluate cleanly on 2022 val
    bench = load_benchmark_matrices(load_p08_cfg())
    boost4 = ["gbm", "xgboost", "lightgbm", "catboost"]
    detector = OODDetector().fit(X_raw.loc[tr_22], oof_boost4_preds=bench.oof_preds[boost4])
    ood_22 = detector.evaluate(X_raw.loc[va_22], meta_query=meta.loc[va_22], boost4_preds=bench.v22_preds[boost4])
    ens_preds_22 = clean_preds["huber_log_stack_top5"]
    ood_22["actual"] = y_22
    ood_22["predicted_ens"] = ens_preds_22
    ood_22["predicted_ridge"] = clean_preds["ridge"]

    ood_summary_rows = []
    # Overall warned vs non-warned comparison
    for lbl, sub in [("all_2022", ood_22), ("ood_warned_any", ood_22[ood_22["is_ood_warned"]]), ("in_distribution_ok", ood_22[~ood_22["is_ood_warned"]])]:
        if sub.empty:
            continue
        met_e = valuation_metrics(sub["actual"], sub["predicted_ens"])
        met_r = valuation_metrics(sub["actual"], sub["predicted_ridge"])
        ood_summary_rows.append({
            "cohort": lbl,
            "count": len(sub),
            "pct_of_2022": round(len(sub) / len(ood_22) * 100.0, 2),
            "ens_rmsle": met_e["rmsle"],
            "ens_mae": met_e["mae"],
            "ens_mdape_pct": met_e["mdape_pct"],
            "ridge_rmsle": met_r["rmsle"],
            "ridge_mae": met_r["mae"],
            "note": "heuristic_screening_only_no_guarantee",
        })
    for fcol in ("flag_unsupported_contract", "flag_impossible_geometry", "flag_unseen_category", "flag_range_extrapolation", "flag_high_missingness", "flag_high_disagreement"):
        sub = ood_22[ood_22[fcol]]
        met_e = valuation_metrics(sub["actual"], sub["predicted_ens"]) if not sub.empty else {"rmsle": np.nan, "mae": np.nan, "mdape_pct": np.nan}
        met_r = valuation_metrics(sub["actual"], sub["predicted_ridge"]) if not sub.empty else {"rmsle": np.nan, "mae": np.nan}
        ood_summary_rows.append({
            "cohort": fcol,
            "count": len(sub),
            "pct_of_2022": round(len(sub) / len(ood_22) * 100.0, 2),
            "ens_rmsle": met_e["rmsle"],
            "ens_mae": met_e["mae"],
            "ens_mdape_pct": met_e["mdape_pct"],
            "ridge_rmsle": met_r["rmsle"],
            "ridge_mae": met_r["mae"],
            "note": f"oof_p95_spread={detector.boost4_spread_p95:.4f}",
        })
    pd.DataFrame(ood_summary_rows).to_csv(ROOT / "reports" / "ood_validation.csv", index=False)
    pd.DataFrame(ood_summary_rows).to_csv(rep_dir / "ood_validation.csv", index=False)

    # Save detector artifact for T17 test parity (purely train/OOF thresholds, zero sealed info)
    cache_dir = ROOT / cfg["cache_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, cache_dir / "ood_detector.joblib")

    # Robustness Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sub_miss = rob_df[rob_df["perturbation_kind"] == "random_missingness"].copy()
    sub_miss["rate"] = sub_miss["perturbation_level"].astype(float) * 100.0
    for mname in models_eval:
        b = sub_miss[sub_miss["model"] == mname].sort_values("rate")
        axes[0].plot(b["rate"], b["delta_rmsle"], marker="o", label=mname)
    axes[0].set_title("Random MCAR Missingness Stress (+Derived Recompute, 2022 Val)")
    axes[0].set_xlabel("Missing Rate (%)")
    axes[0].set_ylabel("ΔRMSLE vs Clean 2022")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    sub_grp = rob_df[rob_df["perturbation_kind"].isin(["numeric_noise", "group_missingness", "single_key_missing"])].copy()
    sub_grp["label"] = sub_grp["perturbation_kind"].str.replace("_", " ") + ": " + sub_grp["perturbation_level"].astype(str)
    piv_r = sub_grp.pivot(index="label", columns="model", values="delta_rmsle")
    piv_r = piv_r.reindex(piv_r.mean(axis=1).sort_values().index)
    piv_r.plot(kind="barh", ax=axes[1], width=0.78)
    axes[1].set_title("Group Missingness, Key Feature Loss & Multiplicative Noise Stress")
    axes[1].set_xlabel("ΔRMSLE vs Clean 2022")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "robustness_degradation.png", dpi=140)
    plt.close(fig)

    summary = {
        "phase": "10",
        "analysis": "D_robustness_and_ood",
        "profile": profile,
        "protected_targets_opened": False,
        "perturbation_runs": len(rob_df),
        "ood_warned_pct_2022": round(float(ood_22["is_ood_warned"].mean() * 100.0), 2),
        "oof_boost4_p95_spread": detector.boost4_spread_p95,
        "peak_working_set_bytes": peak_working_set_bytes(),
    }
    (rep_dir / "robustness_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        print(json.dumps(run_robustness_and_ood("full"), indent=2))
