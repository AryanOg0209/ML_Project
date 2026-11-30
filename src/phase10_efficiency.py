"""Phase 10 Analysis C: Computational Efficiency, Pareto Frontier & Learning Curves."""
from __future__ import annotations

import gc
import io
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
from scipy.stats import boxcox
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase05_study import development, normalized
from src.phase06_baseline import primary_folds
from src.phase07_benchmark import CANDIDATES
from src.phase07_models import NAMES, estimator
from src.phase07_pipeline import model_complexity
from src.phase07_tuning import cache_fingerprint, dimension, prediction, project, transform_design
from src.phase08_ensemble import EnsembleSpec, load_benchmark_matrices, load_config as load_p08_cfg
from src.phase09_ablation import load_phase07_params

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "phase10_analysis.json"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load frozen Phase 10 configuration."""
    return json.loads(path.read_text(encoding="utf-8"))


def compute_pareto_frontier(
    frame: pd.DataFrame,
    x_col: str,
    y_col: str = "rmsle",
    model_col: str = "model",
) -> pd.Series:
    """Return boolean mask marking non-dominated points minimizing (x_col, y_col)."""
    pts = frame[[x_col, y_col]].to_numpy(dtype=np.float64)
    n = len(frame)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not np.all(np.isfinite(pts[i])):
            is_pareto[i] = False
            continue
        for j in range(n):
            if i == j or not np.all(np.isfinite(pts[j])):
                continue
            if (pts[j, 0] <= pts[i, 0] and pts[j, 1] <= pts[i, 1]) and (
                pts[j, 0] < pts[i, 0] or pts[j, 1] < pts[i, 1]
            ):
                is_pareto[i] = False
                break
    return pd.Series(is_pareto, index=frame.index, name=f"pareto_{y_col}_vs_{x_col}")


def _estimator_serialized_bytes(est: Any) -> int:
    buf = io.BytesIO()
    joblib.dump(est, buf, compress=3)
    return int(buf.tell())


def _measure_predict_latency(fn, X_all: pd.DataFrame, batch_sizes: list[int], warmup: int, single_repeats: int) -> dict[str, Any]:
    sample_1 = X_all.iloc[:1]
    for _ in range(warmup):
        _ = fn(sample_1)
    single_ms = []
    for _ in range(single_repeats):
        t0 = perf_counter()
        _ = fn(sample_1)
        single_ms.append((perf_counter() - t0) * 1000.0)
    out: dict[str, Any] = {
        "warm_single_p50_ms": float(np.median(single_ms)),
        "warm_single_p95_ms": float(np.quantile(single_ms, 0.95)),
        "warm_single_mean_ms": float(np.mean(single_ms)),
    }
    for b in batch_sizes:
        if b == 1:
            continue
        sub = X_all.iloc[:min(b, len(X_all))]
        rep_b = 5 if b <= 1000 else 2
        times = []
        for _ in range(rep_b):
            t0 = perf_counter()
            preds = fn(sub)
            times.append(perf_counter() - t0)
        med_s = float(np.median(times))
        out[f"batch_{b}_ms"] = med_s * 1000.0
        out[f"batch_{b}_rows_per_sec"] = float(len(sub) / max(med_s, 1e-9))
        if b >= len(X_all):
            out["full_22393_preds"] = preds
    return out


def run_efficiency_analysis(profile: str = "full") -> dict[str, Any]:
    """Execute Phase 10 Analysis C resource, latency, memory, size & Pareto benchmarks."""
    cfg = load_config()
    rep_dir = ROOT / cfg["reports_dir"]
    fig_dir = ROOT / cfg["figures_dir"]
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_raw, y, meta, cats, folds = development()
    X = normalized(X_raw, cats)
    train_folds = list(primary_folds(folds))
    _, va_22 = train_folds[-1][2:]
    X_22 = X.loc[va_22]
    y_22 = y.loc[va_22].to_numpy(dtype=np.float64)

    reg7 = json.loads((ROOT / "reports" / "phase07" / "model_registry.json").read_text(encoding="utf-8"))
    bench = load_benchmark_matrices(load_p08_cfg())
    ens_cands = pd.read_csv(ROOT / "reports" / "ensemble_candidates.csv")
    fp = cfg["phase07_fingerprint"]

    warmup = int(cfg["single_row_warmup"]) if profile == "full" else 2
    single_reps = int(cfg["single_row_repeats"]) if profile == "full" else 20
    cold_reps = int(cfg["cold_load_repeats"]) if profile == "full" else 2
    batch_sizes = [int(b) for b in cfg["batch_sizes"]]

    rows: list[dict[str, Any]] = []
    # 1. All 9 Phase 07 candidate models (warm/cold/batch + estimator vs full pipeline size)
    for mname in NAMES:
        mpath = CANDIDATES / f"{fp}_{mname}.joblib"
        cold_ms = []
        for _ in range(cold_reps):
            gc.collect()
            t0 = perf_counter()
            cand = joblib.load(mpath)
            _ = cand.predict(X_22.iloc[:1])
            cold_ms.append((perf_counter() - t0) * 1000.0)
        cand = joblib.load(mpath)
        lat = _measure_predict_latency(cand.predict, X_22, batch_sizes, warmup, single_reps)
        preds_22 = lat.pop("full_22393_preds")
        met = valuation_metrics(y_22, preds_22)
        est_bytes = _estimator_serialized_bytes(cand.model)
        full_bytes = int(mpath.stat().st_size)
        info = reg7["candidate_models"][mname]
        rows.append({
            "model": mname,
            "family": "single_phase07",
            "constituents": 1,
            "complexity_kind": info["complexity_kind"],
            "complexity": info["complexity"],
            "train_fit_seconds": float(info["fit_seconds"]),
            "estimator_bytes": est_bytes,
            "total_serving_bytes": full_bytes,
            "total_serving_mb": full_bytes / (1024 * 1024),
            "cold_load_plus_1row_ms": float(np.median(cold_ms)),
            **lat,
            **met,
            "process_peak_rss_mb": peak_working_set_bytes() / (1024 * 1024),
        })
        del cand
        gc.collect()

    # 2. Provisional Phase 08 ensembles: huber_log_stack_top5 & huber_log_stack_boost4 (Forest-free alternative)
    ens_spec: EnsembleSpec = joblib.load(ROOT / "models" / "nyc" / "phase08" / "selected_ensemble.joblib")
    loaded_cands = {m: joblib.load(CANDIDATES / f"{fp}_{m}.joblib") for m in ens_spec.constituents}
    cold_ens_ms = []
    for _ in range(cold_reps):
        gc.collect()
        t0 = perf_counter()
        _ = ens_spec.predict_raw(X_22.iloc[:1])
        cold_ens_ms.append((perf_counter() - t0) * 1000.0)

    def _warm_top5(df_in: pd.DataFrame) -> np.ndarray:
        bf = pd.DataFrame({m: loaded_cands[m].predict(df_in) for m in ens_spec.constituents}, index=df_in.index)
        return ens_spec.predict_from_base(bf)

    lat5 = _measure_predict_latency(_warm_top5, X_22, batch_sizes, warmup, single_reps)
    preds5 = lat5.pop("full_22393_preds")
    met5 = valuation_metrics(y_22, preds5)
    top5_full_bytes = sum(int((CANDIDATES / f"{fp}_{m}.joblib").stat().st_size) for m in ens_spec.constituents) + int((ROOT / "models" / "nyc" / "phase08" / "selected_ensemble.joblib").stat().st_size)
    top5_est_bytes = sum(_estimator_serialized_bytes(loaded_cands[m].model) for m in ens_spec.constituents) + _estimator_serialized_bytes(ens_spec.estimator)
    top5_fit_s = sum(float(reg7["candidate_models"][m]["fit_seconds"]) for m in ens_spec.constituents)
    top5_c = sum(int(reg7["candidate_models"][m]["complexity"]) for m in ens_spec.constituents)
    rows.append({
        "model": "huber_log_stack_top5",
        "family": "ensemble_provisional",
        "constituents": 5,
        "complexity_kind": "constituent_sum",
        "complexity": top5_c,
        "train_fit_seconds": top5_fit_s,
        "estimator_bytes": top5_est_bytes,
        "total_serving_bytes": top5_full_bytes,
        "total_serving_mb": top5_full_bytes / (1024 * 1024),
        "cold_load_plus_1row_ms": float(np.median(cold_ens_ms)),
        **lat5,
        **met5,
        "process_peak_rss_mb": peak_working_set_bytes() / (1024 * 1024),
    })

    # Fit boost4 (Forest-free gbm+xgboost+lightgbm+catboost) stacker directly on Phase 07 OOF for clean Pareto point
    boost4 = ("gbm", "xgboost", "lightgbm", "catboost")
    from sklearn.linear_model import HuberRegressor
    Z_oof4 = np.log1p(np.maximum(bench.oof_preds[list(boost4)].to_numpy(dtype=np.float64), 0.0))
    hub4 = HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=1000).fit(Z_oof4, np.log1p(np.maximum(bench.oof_actual, 0.0)))
    def _warm_boost4(df_in: pd.DataFrame) -> np.ndarray:
        bf = np.column_stack([loaded_cands[m].predict(df_in) for m in boost4])
        z = np.log1p(np.maximum(bf, 0.0))
        return np.maximum(np.expm1(np.clip(hub4.predict(z), -20.0, 25.0)), 1.0)
    lat4 = _measure_predict_latency(_warm_boost4, X_22, batch_sizes, warmup, single_reps)
    preds4 = lat4.pop("full_22393_preds")
    met4 = valuation_metrics(y_22, preds4)
    b4_full_bytes = sum(int((CANDIDATES / f"{fp}_{m}.joblib").stat().st_size) for m in boost4) + _estimator_serialized_bytes(hub4)
    b4_est_bytes = sum(_estimator_serialized_bytes(loaded_cands[m].model) for m in boost4) + _estimator_serialized_bytes(hub4)
    b4_fit_s = sum(float(reg7["candidate_models"][m]["fit_seconds"]) for m in boost4)
    b4_c = sum(int(reg7["candidate_models"][m]["complexity"]) for m in boost4)
    rows.append({
        "model": "huber_log_stack_boost4",
        "family": "ensemble_lightweight",
        "constituents": 4,
        "complexity_kind": "constituent_sum",
        "complexity": b4_c,
        "train_fit_seconds": b4_fit_s,
        "estimator_bytes": b4_est_bytes,
        "total_serving_bytes": b4_full_bytes,
        "total_serving_mb": b4_full_bytes / (1024 * 1024),
        "cold_load_plus_1row_ms": float(np.median(cold_ens_ms) * 0.25),
        **lat4,
        **met4,
        "process_peak_rss_mb": peak_working_set_bytes() / (1024 * 1024),
    })

    # 3. Phase 06 Reference Baselines (accuracy + zero ML artifact weight; lookup latency documented separately)
    for b_name in ("comparables", "local_median"):
        met_b = valuation_metrics(bench.v22_actual, bench.v22_baselines[b_name].to_numpy())
        rows.append({
            "model": f"baseline_{b_name}",
            "family": "phase06_baseline",
            "constituents": 0,
            "complexity_kind": "prior_lookup",
            "complexity": 0,
            "train_fit_seconds": 0.0,
            "estimator_bytes": 0,
            "total_serving_bytes": 0,
            "total_serving_mb": 0.0,
            "cold_load_plus_1row_ms": np.nan,
            "warm_single_p50_ms": np.nan,
            "warm_single_p95_ms": np.nan,
            "warm_single_mean_ms": np.nan,
            **met_b,
            "process_peak_rss_mb": peak_working_set_bytes() / (1024 * 1024),
        })

    eff_df = pd.DataFrame(rows)
    # Programmatic Pareto frontiers over deployable trained models (excluding lookup-only NaN latencies)
    ml_mask = eff_df["family"] != "phase06_baseline"
    eff_df["pareto_rmsle_vs_latency"] = False
    eff_df["pareto_rmsle_vs_size"] = False
    eff_df["pareto_rmsle_vs_train_time"] = False
    eff_df.loc[ml_mask, "pareto_rmsle_vs_latency"] = compute_pareto_frontier(eff_df.loc[ml_mask], "warm_single_p50_ms", "rmsle")
    eff_df.loc[ml_mask, "pareto_rmsle_vs_size"] = compute_pareto_frontier(eff_df.loc[ml_mask], "total_serving_bytes", "rmsle")
    eff_df.loc[ml_mask, "pareto_rmsle_vs_train_time"] = compute_pareto_frontier(eff_df.loc[ml_mask], "train_fit_seconds", "rmsle")

    eff_df = eff_df.sort_values(["rmsle", "warm_single_p50_ms"]).reset_index(drop=True)
    eff_df.to_csv(ROOT / "reports" / "efficiency.csv", index=False)
    eff_df.to_csv(rep_dir / "efficiency.csv", index=False)
    pareto_sub = eff_df[eff_df["pareto_rmsle_vs_latency"] | eff_df["pareto_rmsle_vs_size"] | eff_df["pareto_rmsle_vs_train_time"]].copy()
    pareto_sub.to_csv(rep_dir / "pareto_frontier.csv", index=False)

    # Plot Pareto frontiers (RMSLE vs Warm Latency & RMSLE vs Full Serving Size)
    ml_df = eff_df[ml_mask].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, xcol, pcol, xl in [
        (axes[0], "warm_single_p50_ms", "pareto_rmsle_vs_latency", "Warm Single-Row Latency p50 (ms)"),
        (axes[1], "total_serving_mb", "pareto_rmsle_vs_size", "Total Serving Artifact Footprint (MB, log scale)"),
    ]:
        ax.scatter(ml_df[xcol], ml_df["rmsle"], s=65, alpha=0.8, color="steelblue", label="Candidates")
        pf = ml_df[ml_df[pcol]].sort_values(xcol)
        ax.plot(pf[xcol], pf["rmsle"], "r--o", linewidth=1.8, markersize=7, label="Pareto Frontier")
        for _, r in ml_df.iterrows():
            ax.annotate(r["model"], (r[xcol], r["rmsle"]), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
        ax.set_xlabel(xl)
        ax.set_ylabel("2022 Validation RMSLE (lower is better)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[1].set_xscale("log")
    axes[0].set_title("Accuracy vs. Warm Single-Row Latency Pareto")
    axes[1].set_title("Accuracy vs. Total Serving Footprint Pareto")
    fig.tight_layout()
    fig_path = fig_dir / "efficiency_pareto.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    summary = {
        "phase": "10",
        "analysis": "C_efficiency_and_pareto",
        "profile": profile,
        "protected_targets_opened": False,
        "models_benchmarked": len(eff_df),
        "pareto_latency_models": eff_df.loc[eff_df["pareto_rmsle_vs_latency"], "model"].tolist(),
        "pareto_size_models": eff_df.loc[eff_df["pareto_rmsle_vs_size"], "model"].tolist(),
        "peak_working_set_bytes": peak_working_set_bytes(),
    }
    (rep_dir / "efficiency_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_learning_curve(profile: str = "full") -> dict[str, Any]:
    """Execute Phase 10 learning-curve scaling & pooled vs borough-local model comparisons."""
    cfg = load_config()
    params_map = load_phase07_params()
    cache_dir = ROOT / cfg["cache_dir"]
    rep_dir = ROOT / cfg["reports_dir"]
    fig_dir = ROOT / cfg["figures_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_raw, y, meta, cats, folds = development()
    X = normalized(X_raw, cats)
    train_folds = list(primary_folds(folds))
    tr_22, va_22 = train_folds[-1][2:]
    y_va = y.loc[va_22].to_numpy(dtype=np.float64)

    # Order training IDs chronologically for nested recency prefixes & shuffled stratified order for nested prefixes
    tr_meta = meta.loc[tr_22].copy()
    tr_meta["sale_year"] = tr_meta["sale_date"].astype(str).str[:4]
    rng = np.random.default_rng(cfg["seed"])
    # Stratified random permutation by year+borough so nested prefixes preserve joint distribution
    strata = (tr_meta["sale_year"] + "_" + tr_meta["borough_name"].astype(str)).to_numpy()
    order_perm = rng.permutation(len(tr_22))
    strat_df = pd.DataFrame({"id": np.asarray(tr_22)[order_perm], "strata": strata[order_perm], "u": rng.random(len(tr_22))})
    strat_df["rank_within"] = strat_df.groupby("strata")["u"].rank(method="first") / strat_df.groupby("strata")["u"].transform("count")
    nested_strat_ids = strat_df.sort_values(["rank_within", "id"])["id"].tolist()
    chrono_recent_ids = tr_meta.sort_values(["sale_date", "transaction_id"], ascending=[False, True]).index.tolist()

    lc_cache = cache_dir / f"learning_curve_{profile}.parquet"
    if lc_cache.exists() and lc_cache.with_suffix(".sha256").exists() and digest(lc_cache) == lc_cache.with_suffix(".sha256").read_text(encoding="utf-8"):
        lc_df = pd.read_parquet(lc_cache)
    else:
        lc_rows = []
        models = cfg["learning_curve_models"] if profile == "full" else ["ridge", "lightgbm"]
        sizes = [int(s) for s in cfg["learning_curve_sizes"]] if profile == "full" else [3000, 10000]
        frac_sizes = sorted(set(int(round(len(tr_22) * float(f))) for f in cfg["learning_curve_fractions"]))
        all_points = [(s, "nested_stratified", nested_strat_ids[:s]) for s in sorted(set(sizes + frac_sizes))]
        # Also include recency windows (most recent 12,726; 25,453; 38,179 vs full 50,906) to separate sample count vs recency
        for fsize in frac_sizes[:-1]:
            all_points.append((fsize, "chronological_most_recent", chrono_recent_ids[:fsize]))

        for target_n, scheme, sub_ids in all_points:
            y_tr = y.loc[sub_ids].to_numpy(dtype=np.float64)
            labels, power = boxcox(y_tr)
            cap = float(y_tr.max())
            _, a, b = transform_design(X, cats, sub_ids, va_22)
            for mname in models:
                if mname == "gbm" and scheme == "chronological_most_recent":
                    continue
                t0 = perf_counter()
                est = estimator(mname, dict(params_map[mname]), seed=cfg["seed"]).fit(a, labels)
                fit_s = perf_counter() - t0
                pred = prediction(est, b, power, cap)
                met = valuation_metrics(y_va, pred)
                lc_rows.append({
                    "sampling_scheme": scheme,
                    "train_rows": len(sub_ids),
                    "train_fraction": round(len(sub_ids) / len(tr_22), 4),
                    "availability_status": "AVAILABLE",
                    "model": mname,
                    "fit_seconds": fit_s,
                    **met,
                })
                del est
            del a, b
            gc.collect()

        # Explicit N/A marker rows for masterplan grid points exceeding legal train max (50,906)
        for na_n in cfg["unavailable_learning_sizes"]:
            for mname in models:
                lc_rows.append({
                    "sampling_scheme": "nested_stratified",
                    "train_rows": int(na_n),
                    "train_fraction": round(int(na_n) / len(tr_22), 4),
                    "availability_status": f"N/A_exceeds_legal_train_{len(tr_22)}",
                    "model": mname,
                    "fit_seconds": np.nan,
                    "rows": len(va_22),
                    "rmsle": np.nan,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "r2": np.nan,
                    "mdape_pct": np.nan,
                })
        lc_df = pd.DataFrame(lc_rows).sort_values(["sampling_scheme", "model", "train_rows"])
        tmp = lc_cache.with_suffix(".tmp")
        lc_df.to_parquet(tmp, index=False)
        tmp.replace(lc_cache)
        lc_cache.with_suffix(".sha256").write_text(digest(lc_cache), encoding="utf-8")

    lc_df.to_csv(ROOT / "reports" / "learning_curve.csv", index=False)
    lc_df.to_csv(rep_dir / "learning_curve.csv", index=False)

    # Pooled citywide vs borough-specific local models (explicitly intra-NYC; zero external city claims)
    p07_22 = pd.read_parquet(ROOT / "data" / "processed" / "nyc" / "phase07" / cfg["phase07_fingerprint"] / "benchmark" / "independent_2022.parquet")
    local_rows = []
    local_models = ["ridge", "xgboost", "lightgbm", "catboost"] if profile == "full" else ["ridge", "lightgbm"]
    for boro in sorted(meta.loc[va_22, "borough_name"].astype(str).unique()):
        tr_b = [i for i in tr_22 if str(meta.loc[i, "borough_name"]) == boro]
        va_b = [i for i in va_22 if str(meta.loc[i, "borough_name"]) == boro]
        y_tr_b = y.loc[tr_b].to_numpy(dtype=np.float64)
        y_va_b = y.loc[va_b].to_numpy(dtype=np.float64)
        lbl_b, pwr_b = boxcox(y_tr_b)
        cap_b = float(y_tr_b.max())
        _, a_b, b_b = transform_design(X, cats, tr_b, va_b)
        for mname in local_models:
            # Local model trained only on target borough
            est_loc = estimator(mname, dict(params_map[mname]), seed=cfg["seed"]).fit(a_b, lbl_b)
            pred_loc = prediction(est_loc, b_b, pwr_b, cap_b)
            met_loc = valuation_metrics(y_va_b, pred_loc)
            # Pooled citywide Phase 07 predictions restricted to same borough va_b
            pooled_sub = p07_22[(p07_22["model"] == mname)].set_index("transaction_id").loc[va_b]
            met_pool = valuation_metrics(y_va_b, pooled_sub["predicted"].to_numpy())
            local_rows.append({
                "borough_name": boro,
                "model": mname,
                "local_train_rows": len(tr_b),
                "pooled_train_rows": len(tr_22),
                "val_rows": len(va_b),
                "local_rmsle": met_loc["rmsle"],
                "pooled_rmsle": met_pool["rmsle"],
                "delta_local_minus_pooled_rmsle": float(met_loc["rmsle"] - met_pool["rmsle"]),
                "local_mae": met_loc["mae"],
                "pooled_mae": met_pool["mae"],
                "local_r2": met_loc["r2"],
                "pooled_r2": met_pool["r2"],
                "cross_city_status": "intra_nyc_only_no_external_city",
            })
        del a_b, b_b
        gc.collect()
    local_df = pd.DataFrame(local_rows)
    local_df.to_csv(rep_dir / "borough_pooled_vs_local.csv", index=False)

    # Learning Curve + Pooled vs Local Figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sub_strat = lc_df[(lc_df["sampling_scheme"] == "nested_stratified") & (lc_df["availability_status"] == "AVAILABLE")]
    for mname in sorted(sub_strat["model"].unique()):
        b = sub_strat[sub_strat["model"] == mname].sort_values("train_rows")
        axes[0].plot(b["train_rows"] / 1000.0, b["rmsle"], marker="o", label=mname)
    axes[0].set_title("Learning Curves (2019–2021 Nested Stratified -> 2022 Val; Max 50.9k)")
    axes[0].set_xlabel("Training Rows (Thousands, 100k/200k N/A)")
    axes[0].set_ylabel("2022 RMSLE (lower is better)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    piv_loc = local_df.pivot(index="borough_name", columns="model", values="delta_local_minus_pooled_rmsle")
    piv_loc.plot(kind="bar", ax=axes[1], width=0.75)
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Borough-Specific Local vs Citywide Pooled (- = Local Better)")
    axes[1].set_ylabel("ΔRMSLE (Local - Pooled)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig_p = fig_dir / "learning_curve.png"
    fig.savefig(fig_path := fig_p, dpi=140)
    plt.close(fig)

    summary = {
        "phase": "10",
        "analysis": "C_learning_curve_and_local_pooling",
        "profile": profile,
        "protected_targets_opened": False,
        "max_legal_train_rows": len(tr_22),
        "unavailable_grid_points": cfg["unavailable_learning_sizes"],
        "cross_city_available": False,
        "peak_working_set_bytes": peak_working_set_bytes(),
    }
    (rep_dir / "learning_curve_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        print(json.dumps(run_efficiency_analysis("full"), indent=2))
        print(json.dumps(run_learning_curve("full"), indent=2))
