"""Phase 09 Analyses B & E: Visualization, segment error analysis, provenance & stability audits."""
from __future__ import annotations

import gc
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import inv_boxcox
from scipy.stats import boxcox, ks_2samp, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import HuberRegressor, Ridge, RidgeCV
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase05_study import development, normalized
from src.phase06_baseline import primary_folds
from src.phase06_uncertainty import paired_intervals
from src.phase07_benchmark import CANDIDATES
from src.phase07_instability import bound_numeric_covariates
from src.phase07_models import estimator
from src.phase07_tuning import CACHE, cache_fingerprint, prediction, transform_design
from src.phase08_ensemble import EnsembleSpec, blend_predictions, fit_simplex_weights, load_benchmark_matrices, load_config as load_p08_cfg
from src.phase09_ablation import load_config, load_phase07_params
from src.portability import artifact_path

ROOT = Path(__file__).resolve().parents[1]
SUSPICIOUS_TX_ID = "a76deff757ac29d42779cf8e023e6b3c44bdcf4e4b73ae86d61e2ef0f8e2c2d5"


def _ensure_dirs(cfg: dict[str, Any]) -> tuple[Path, Path, Path]:
    cache_dir = ROOT / cfg["cache_dir"]
    rep_dir = ROOT / cfg["reports_dir"]
    fig_dir = ROOT / cfg["figures_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir, rep_dir, fig_dir


def _load_aligned_all_models() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load verified OOF and 2022 matrices with all 9 Phase 07 models, comparables, and selected ensemble."""
    p08_cfg = load_p08_cfg()
    bench = load_benchmark_matrices(p08_cfg)
    ens_oof = pd.read_parquet(ROOT / "data" / "processed" / "nyc" / "phase08" / "predictions_oof_nested.parquet")
    ens_22 = pd.read_parquet(ROOT / "data" / "processed" / "nyc" / "phase08" / "predictions_2022.parquet")

    # Assemble long aligned frame for independent_2022 (all 22,393 rows)
    v22_frames = []
    meta_22 = bench.v22_meta.copy()
    for m in bench.models:
        v22_frames.append(meta_22.assign(partition="independent_2022", model=m, actual=bench.v22_actual, predicted=bench.v22_preds[m].to_numpy()).reset_index())
    v22_frames.append(meta_22.assign(partition="independent_2022", model="baseline_comparables", actual=bench.v22_actual, predicted=bench.v22_baselines["comparables"].to_numpy()).reset_index())
    sel_22 = ens_22[ens_22["model"] == "huber_log_stack_top5"].set_index("transaction_id").loc[meta_22.index]
    v22_frames.append(meta_22.assign(partition="independent_2022", model="huber_log_stack_top5", actual=bench.v22_actual, predicted=sel_22["predicted"].to_numpy()).reset_index())

    # Assemble long aligned frame for oof (34,201 all models/comparables; folds 2..5 = 24,608 for stacker)
    oof_frames = []
    meta_oof = bench.oof_meta.copy()
    for m in bench.models:
        oof_frames.append(meta_oof.assign(partition="oof", model=m, actual=bench.oof_actual, predicted=bench.oof_preds[m].to_numpy()).reset_index())
    oof_frames.append(meta_oof.assign(partition="oof", model="baseline_comparables", actual=bench.oof_actual, predicted=bench.oof_baselines["comparables"].to_numpy()).reset_index())
    sel_oof = ens_oof[ens_oof["model"] == "huber_log_stack_top5"].set_index("transaction_id")
    m_oof_sub = meta_oof.loc[sel_oof.index]
    oof_frames.append(m_oof_sub.assign(partition="nested_oof", model="huber_log_stack_top5", actual=sel_oof["actual"].to_numpy(), predicted=sel_oof["predicted"].to_numpy()).reset_index())

    return pd.concat(oof_frames, ignore_index=True), pd.concat(v22_frames, ignore_index=True), bench.registry


def plot_ablation_and_selection(rep_dir: Path, fig_dir: Path) -> dict[str, Any] | None:
    """Plot Analysis A group ablation deltas and MI selection curve when Analysis A CSVs exist."""
    ab_path = ROOT / "reports" / "ablation_groups.csv"
    sel_path = ROOT / "reports" / "feature_selection.csv"
    if not ab_path.exists() or not sel_path.exists():
        return None
    ab = pd.read_csv(ab_path)
    sel = pd.read_csv(sel_path)

    sub_ab = ab[(ab["partition"] == "independent_2022") & (ab["mode"].isin(["leave_one_group_out", "leave_bundle_out"])) & (ab["model"].isin(["ridge", "lightgbm", "catboost", "gbm", "huber_log_stack_top5"]))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if not sub_ab.empty:
        piv = sub_ab.pivot_table(index="condition", columns="model", values="delta_rmsle_vs_full")
        piv = piv.reindex(piv.mean(axis=1).sort_values(ascending=True).index)
        piv.plot(kind="barh", ax=axes[0], width=0.78)
        axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1)
        axes[0].set_title("Leave-One-Group-Out ΔRMSLE vs Full 59 (2022 Val)")
        axes[0].set_xlabel("ΔRMSLE (+ = worse without group)")
        axes[0].legend(fontsize=8)

    sub_sel = sel[(sel["partition"] == "independent_2022") & (~sel["tuned_for_subset"])]
    if not sub_sel.empty:
        for mname in ["ridge", "tree", "forest", "xgboost", "lightgbm", "catboost", "gbm"]:
            blk = sub_sel[sub_sel["model"] == mname].sort_values("k")
            if not blk.empty:
                axes[1].plot(blk["k"], blk["rmsle"], marker="o", label=mname)
        ret = sel[(sel["partition"] == "independent_2022") & (sel["tuned_for_subset"])]
        for _, r in ret.iterrows():
            axes[1].scatter([r["k"]], [r["rmsle"]], marker="*", s=130, zorder=6, label=f"{r['model']} (retuned)")
        axes[1].set_title("Train-Only MI Top-k Selection Curve (2022 Val)")
        axes[1].set_xlabel("Number of Raw Features Retained (k)")
        axes[1].set_ylabel("RMSLE (lower is better)")
        axes[1].grid(alpha=0.25)
        axes[1].legend(fontsize=8)

    fig.tight_layout()
    out = fig_dir / "ablation_and_selection_curves.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return {"figure": str(out.relative_to(ROOT)), "size_bytes": out.stat().st_size, "backing_csv": "reports/ablation_groups.csv;reports/feature_selection.csv"}


def run_visualization(profile: str = "full") -> dict[str, Any]:
    """Execute Phase 09 Analysis B visualization suite with CSV audit backing."""
    cfg = load_config()
    _, rep_dir, fig_dir = _ensure_dirs(cfg)
    X_raw, y, meta, cats, folds = development()
    X = normalized(X_raw, cats)
    train_folds = list(primary_folds(folds))
    tr_22, va_22 = train_folds[-1][2:]
    _, v22_long, _ = _load_aligned_all_models()

    manifest_rows: list[dict[str, Any]] = []

    # 1. Price & log1p distributions (Train 2019-2021 vs Validation 2022)
    y_tr = y.loc[tr_22].to_numpy(dtype=np.float64)
    y_va = y.loc[va_22].to_numpy(dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(np.clip(y_tr / 1e6, 0.0, 3.5), bins=50, alpha=0.55, density=True, label="Train 2019-2021")
    axes[0].hist(np.clip(y_va / 1e6, 0.0, 3.5), bins=50, alpha=0.55, density=True, label="Val 2022")
    axes[0].set_title(f"Actual Sale Price ($M, clipped at $3.5M; max=${max(y_tr.max(), y_va.max())/1e6:.1f}M)")
    axes[0].set_xlabel("Sale Price ($ Millions)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].hist(np.log1p(y_tr), bins=60, alpha=0.55, density=True, label=f"Train (med=${np.median(y_tr):,.0f})")
    axes[1].hist(np.log1p(y_va), bins=60, alpha=0.55, density=True, label=f"Val 2022 (med=${np.median(y_va):,.0f})")
    axes[1].set_title("Log1p(Sale Price) Distribution Shift")
    axes[1].set_xlabel("log1p(sale_price)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    fig.tight_layout()
    p1 = fig_dir / "price_and_log_distributions.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    manifest_rows.append({
        "figure": str(p1.relative_to(ROOT)),
        "size_bytes": p1.stat().st_size,
        "backing_csv": "reports/phase09/temporal_monthly_stats.csv",
        "headline_stat": f"train_median={np.median(y_tr):.0f};val22_median={np.median(y_va):.0f}",
    })

    # 2. Temporal monthly & seasonal trends
    dev_ids = list(tr_22) + list(va_22)
    m_df = meta.loc[dev_ids, ["sale_date", "borough_name"]].copy()
    m_df["actual"] = y.loc[dev_ids].to_numpy(dtype=np.float64)
    m_df["ym"] = m_df["sale_date"].dt.to_period("M").astype(str)
    m_df["cal_month"] = m_df["sale_date"].dt.month
    monthly = m_df.groupby("ym").agg(
        count=("actual", "size"),
        median_price=("actual", "median"),
        q25=("actual", lambda s: float(np.quantile(s, 0.25))),
        q75=("actual", lambda s: float(np.quantile(s, 0.75))),
    ).reset_index().sort_values("ym")
    monthly.to_csv(rep_dir / "temporal_monthly_stats.csv", index=False)

    seasonal = m_df.groupby("cal_month").agg(
        count=("actual", "size"),
        median_price=("actual", "median"),
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax0b = axes[0].twinx()
    xs = np.arange(len(monthly))
    ax0b.bar(xs, monthly["count"], alpha=0.22, color="steelblue", label="Sales Volume")
    axes[0].plot(xs, monthly["median_price"] / 1e3, color="darkred", linewidth=2, label="Median Price ($k)")
    axes[0].fill_between(xs, monthly["q25"] / 1e3, monthly["q75"] / 1e3, color="darkred", alpha=0.14)
    tick_pos = np.arange(0, len(monthly), 6)
    axes[0].set_xticks(tick_pos)
    axes[0].set_xticklabels(monthly["ym"].iloc[tick_pos], rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel("Median Price ($ Thousands)")
    ax0b.set_ylabel("Monthly Transactions")
    axes[0].set_title("Monthly NYC Dev Price & Volume (2019–2022)")

    axes[1].bar(seasonal["cal_month"], seasonal["median_price"] / 1e3, color="teal", alpha=0.75)
    axes[1].set_xticks(range(1, 13))
    axes[1].set_xlabel("Calendar Month")
    axes[1].set_ylabel("Pooled Median Price ($ Thousands)")
    axes[1].set_title("Seasonality by Valuation Month (Dev 2019–2022)")
    fig.tight_layout()
    p2 = fig_dir / "temporal_and_seasonal_trends.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    manifest_rows.append({
        "figure": str(p2.relative_to(ROOT)),
        "size_bytes": p2.stat().st_size,
        "backing_csv": "reports/phase09/temporal_monthly_stats.csv",
        "headline_stat": f"min_month_vol={int(monthly['count'].min())};max_month_vol={int(monthly['count'].max())}",
    })

    # 3. Spatial NYC Coordinate Map (actual price & huber_log_stack_top5 log error)
    ens22 = v22_long[v22_long["model"] == "huber_log_stack_top5"].set_index("transaction_id").loc[va_22]
    coords = X.loc[va_22, ["longitude", "latitude"]].copy()
    coords["log10_price"] = np.log10(np.maximum(ens22["actual"].to_numpy(), 1.0))
    coords["log_error"] = np.log1p(ens22["predicted"].to_numpy()) - np.log1p(ens22["actual"].to_numpy())
    valid_geo = coords["longitude"].between(-74.3, -73.65) & coords["latitude"].between(40.48, 40.95)
    geo = coords.loc[valid_geo]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    hb1 = axes[0].hexbin(geo["longitude"], geo["latitude"], C=geo["log10_price"], gridsize=55, cmap="viridis", reduce_C_function=np.median, mincnt=2)
    plt.colorbar(hb1, ax=axes[0], label="Median log10(Actual Price USD)")
    axes[0].set_title("NYC Spatial Price Gradient (2022 Dev Holdout)")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")

    hb2 = axes[1].hexbin(geo["longitude"], geo["latitude"], C=geo["log_error"], gridsize=55, cmap="coolwarm", vmin=-0.5, vmax=0.5, reduce_C_function=np.mean, mincnt=2)
    plt.colorbar(hb2, ax=axes[1], label="Mean log1p(Pred) - log1p(Actual)")
    axes[1].set_title("huber_log_stack_top5 Spatial Log Residual Map")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    fig.tight_layout()
    p3 = fig_dir / "nyc_spatial_price_and_error_map.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    manifest_rows.append({
        "figure": str(p3.relative_to(ROOT)),
        "size_bytes": p3.stat().st_size,
        "backing_csv": "reports/segment_errors.csv",
        "headline_stat": f"mapped_rows={len(geo)};mean_log_err={geo['log_error'].mean():.4f}",
    })

    # 4. Predicted vs Actual 2x3 Grid (2022 Holdout)
    panel_models = ["ridge", "tree", "forest", "gbm", "catboost", "huber_log_stack_top5"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    rng = np.random.default_rng(cfg["seed"])
    sample_idx = np.sort(rng.choice(len(va_22), size=min(6000, len(va_22)), replace=False))
    for ax, mname in zip(axes.flat, panel_models):
        sub = v22_long[v22_long["model"] == mname].set_index("transaction_id").loc[va_22]
        a_log = np.log10(np.maximum(sub["actual"].to_numpy(), 1.0))
        p_log = np.log10(np.maximum(sub["predicted"].to_numpy(), 1.0))
        met = valuation_metrics(sub["actual"], sub["predicted"])
        ax.scatter(a_log[sample_idx], p_log[sample_idx], s=3, alpha=0.22, color="navy")
        lo, hi = 4.0, 8.0
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{mname}\nRMSLE={met['rmsle']:.4f} | R²={met['r2']:.3f} | MdAPE={met['mdape_pct']:.1f}%", fontsize=9)
        ax.set_xlabel("log10(Actual USD)")
        ax.set_ylabel("log10(Predicted USD)")
    fig.tight_layout()
    p4 = fig_dir / "predicted_vs_actual_grid.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    manifest_rows.append({
        "figure": str(p4.relative_to(ROOT)),
        "size_bytes": p4.stat().st_size,
        "backing_csv": "reports/segment_errors.csv",
        "headline_stat": "models=6;sample_points=6000",
    })

    # 5. Residuals vs Fitted & Heteroscedasticity Check
    het_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for mname, col in [("ridge", "darkorange"), ("gbm", "steelblue"), ("huber_log_stack_top5", "darkgreen")]:
        sub = v22_long[v22_long["model"] == mname].set_index("transaction_id").loc[va_22]
        fit_log = np.log1p(np.maximum(sub["predicted"].to_numpy(), 0.0))
        act_log = np.log1p(np.maximum(sub["actual"].to_numpy(), 0.0))
        log_err = fit_log - act_log
        abs_usd = np.abs(sub["predicted"].to_numpy() - sub["actual"].to_numpy())
        r_log, p_log_het = spearmanr(fit_log, np.abs(log_err))
        r_usd, p_usd_het = spearmanr(fit_log, abs_usd)
        het_rows.append({
            "model": mname,
            "rows": len(sub),
            "spearman_abs_log_err_vs_fitted": float(r_log),
            "p_value_log": float(p_log_het),
            "spearman_abs_usd_err_vs_fitted": float(r_usd),
            "p_value_usd": float(p_usd_het),
            "mean_log_err": float(np.mean(log_err)),
            "sd_log_err": float(np.std(log_err)),
        })
        bins = pd.qcut(fit_log, q=10, labels=False, duplicates="drop")
        df_b = pd.DataFrame({"bin": bins, "fit": fit_log, "abs_log": np.abs(log_err), "log_err": log_err}).groupby("bin").mean()
        axes[0].plot(df_b["fit"], df_b["abs_log"], marker="o", color=col, label=f"{mname} (r={r_log:.3f})")
        axes[1].plot(df_b["fit"], df_b["log_err"], marker="s", color=col, label=f"{mname} (bias={np.mean(log_err):+.3f})")

    het_df = pd.DataFrame(het_rows)
    het_df.to_csv(rep_dir / "heteroscedasticity_stats.csv", index=False)
    axes[0].set_title("Heteroscedasticity: Mean |Log Error| by Predicted Decile")
    axes[0].set_xlabel("Mean log1p(Predicted Price)")
    axes[0].set_ylabel("Mean |log1p(Pred) - log1p(Actual)|")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Calibration Drift: Mean Signed Log Residual by Decile")
    axes[1].set_xlabel("Mean log1p(Predicted Price)")
    axes[1].set_ylabel("Mean log1p(Pred) - log1p(Actual)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p5 = fig_dir / "residuals_and_heteroscedasticity.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    manifest_rows.append({
        "figure": str(p5.relative_to(ROOT)),
        "size_bytes": p5.stat().st_size,
        "backing_csv": "reports/phase09/heteroscedasticity_stats.csv",
        "headline_stat": ";".join(f"{r['model']}:r_log={r['spearman_abs_log_err_vs_fitted']:.3f},r_usd={r['spearman_abs_usd_err_vs_fitted']:.3f}" for r in het_rows),
    })

    # 6. 2D PCA (training-fitted) & Sampled Non-Supervised t-SNE (exploratory only)
    _, a_tr, b_va = transform_design(X, cats, tr_22, va_22)
    pca2 = PCA(n_components=2, random_state=cfg["seed"])
    pca2.fit(a_tr)
    z_va = pca2.transform(b_va)
    n_tsne = min(int(cfg["tsne_sample_size"]), len(va_22))
    tsne_idx = np.sort(rng.choice(len(va_22), size=n_tsne, replace=False))
    z_in = z_va[tsne_idx] if b_va.shape[1] > 50 else b_va[tsne_idx]
    if b_va.shape[1] > 50:
        # Standard Phase 07 PCA-30 pre-compression before t-SNE for numerical stability & speed
        p30 = PCA(n_components=min(30, a_tr.shape[1]), random_state=cfg["seed"]).fit(a_tr)
        z_in = p30.transform(b_va[tsne_idx])
    tsne = TSNE(n_components=2, perplexity=float(cfg["tsne_perplexity"]), random_state=cfg["seed"], init="pca", learning_rate="auto")
    emb = tsne.fit_transform(z_in)

    boro_vals = meta.loc[va_22, "borough_name"].to_numpy()
    boro_codes, boro_uniques = pd.factorize(boro_vals, sort=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for i, bname in enumerate(boro_uniques):
        m = boro_codes[tsne_idx] == i
        axes[0].scatter(z_va[tsne_idx][m, 0], z_va[tsne_idx][m, 1], s=7, alpha=0.45, label=bname)
        axes[1].scatter(emb[m, 0], emb[m, 1], s=7, alpha=0.45, label=bname)
    axes[0].set_title(f"Train-Fitted 2D PCA on 2022 Val (Var Explained={pca2.explained_variance_ratio_.sum():.1%})")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8, markerscale=2)
    axes[1].set_title(f"Exploratory Non-Predictive t-SNE (Dev Sample n={n_tsne}, perplexity={cfg['tsne_perplexity']})")
    axes[1].set_xlabel("t-SNE Dim 1 (Non-Metric)")
    axes[1].set_ylabel("t-SNE Dim 2 (Non-Metric)")
    axes[1].legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    p6 = fig_dir / "latent_projection_pca_tsne.png"
    fig.savefig(p6, dpi=140)
    plt.close(fig)
    del a_tr, b_va
    gc.collect()
    manifest_rows.append({
        "figure": str(p6.relative_to(ROOT)),
        "size_bytes": p6.stat().st_size,
        "backing_csv": "reports/phase07/pca_scree.csv",
        "headline_stat": f"pca2_var={pca2.explained_variance_ratio_.sum():.4f};tsne_n={n_tsne}",
    })

    # Optional plot 7 if ablation CSVs already exist
    p7_info = plot_ablation_and_selection(rep_dir, fig_dir)
    if p7_info:
        manifest_rows.append({**p7_info, "headline_stat": "ablation+mi_curve"})

    pd.DataFrame(manifest_rows).to_csv(rep_dir / "viz_manifest.csv", index=False)
    summary = {
        "phase": "09",
        "analysis": "B_visualization",
        "profile": profile,
        "protected_targets_opened": False,
        "figures_generated": len(manifest_rows),
        "peak_working_set_bytes": peak_working_set_bytes(),
    }
    (rep_dir / "viz_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _assign_extended_segments(meta_sub: pd.DataFrame, X_sub: pd.DataFrame, actual: np.ndarray) -> pd.DataFrame:
    """Attach anonymized diagnostic segment attributes using existing X/meta features."""
    q01, q05, q10, q90, q95, q99 = np.quantile(actual, [0.01, 0.05, 0.10, 0.90, 0.95, 0.99])
    tail_lbl = np.where(actual <= q01, "bottom_1pct",
               np.where(actual <= q05, "bottom_5pct",
               np.where(actual <= q10, "bottom_10pct",
               np.where(actual >= q99, "top_1pct",
               np.where(actual >= q95, "top_5pct",
               np.where(actual >= q90, "top_10pct", "mid_80pct"))))))
    price_tier = np.where(actual < 250_000, "under_250k", np.where(actual >= 2_000_000, "luxury_2m_plus", "250k_to_2m"))

    yb = pd.to_numeric(X_sub["yearbuilt"], errors="coerce")
    era = np.where(yb.isna(), "missing",
          np.where(yb < 1920, "pre_1920",
          np.where(yb < 1950, "1920_1949",
          np.where(yb < 1980, "1950_1979",
          np.where(yb < 2000, "1980_1999", "2000_plus")))))

    miss_cnt = X_sub.isna().sum(axis=1).to_numpy()
    miss_bin = np.where(miss_cnt == 0, "0_missing", np.where(miss_cnt <= 3, "1_to_3_missing", "4_plus_missing"))

    lot_ratio = (pd.to_numeric(X_sub["lotfront"], errors="coerce") * pd.to_numeric(X_sub["lotdepth"], errors="coerce")) / pd.to_numeric(X_sub["lotarea"], errors="coerce").replace(0, np.nan)
    geo_flag = np.where((lot_ratio > 5.0) | (lot_ratio < 0.2), "suspicious_lot_ratio", "normal_geometry")

    return pd.DataFrame({
        "borough_name": meta_sub["borough_name"].astype(str).to_numpy(),
        "property_type": meta_sub["property_type"].astype(str).to_numpy(),
        "sale_year": meta_sub["sale_date"].astype(str).str[:4].to_numpy(),
        "price_segment": meta_sub["price_segment"].astype(str).to_numpy(),
        "price_tail_percentile": tail_lbl,
        "price_tier_fixed": price_tier,
        "yearbuilt_era": era,
        "missing_burden": miss_bin,
        "geometry_flag": geo_flag,
        "missing_count": miss_cnt,
        "lot_bbox_ratio": lot_ratio.to_numpy(dtype=np.float64),
    }, index=meta_sub.index)


def _compute_psi(base_vals: np.ndarray, cur_vals: np.ndarray, bins: int = 10) -> float:
    base = base_vals[np.isfinite(base_vals)]
    cur = cur_vals[np.isfinite(cur_vals)]
    if len(base) < 50 or len(cur) < 50:
        return np.nan
    edges = np.unique(np.quantile(base, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    b_counts = np.histogram(base, bins=edges)[0] / len(base)
    c_counts = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-6
    b_p = np.maximum(b_counts, eps)
    c_p = np.maximum(c_counts, eps)
    return float(np.sum((c_p - b_p) * np.log(c_p / b_p)))


def run_error_analysis(profile: str = "full") -> dict[str, Any]:
    """Execute Phase 09 Analysis E: segment errors, privacy-safe hardest cases, 9170.17, 2019 shift, stacker stability."""
    cfg = load_config()
    _, rep_dir, fig_dir = _ensure_dirs(cfg)
    params_map = load_phase07_params()

    X_raw, y, meta, cats, folds = development()
    X = normalized(X_raw, cats)
    oof_long, v22_long, _ = _load_aligned_all_models()
    all_long = pd.concat([oof_long, v22_long], ignore_index=True)

    # 1. Extended segment errors across all 9 models + baseline_comparables + huber_log_stack_top5
    seg_rows: list[dict[str, Any]] = []
    seg_dims = [
        "borough_name",
        "property_type",
        "sale_year",
        "price_segment",
        "price_tail_percentile",
        "price_tier_fixed",
        "yearbuilt_era",
        "missing_burden",
        "geometry_flag",
    ]
    for part_name in ("independent_2022", "oof", "nested_oof"):
        part_df = all_long[all_long["partition"] == part_name]
        if part_df.empty:
            continue
        # Attach static segment labels per unique transaction_id in partition
        ref_ids = part_df[part_df["model"] == part_df["model"].iloc[0]].drop_duplicates("transaction_id").set_index("transaction_id")
        seg_attr = _assign_extended_segments(meta.loc[ref_ids.index], X_raw.loc[ref_ids.index], ref_ids["actual"].to_numpy())
        for mname, mgrp in part_df.groupby("model"):
            m_indexed = mgrp.set_index("transaction_id")
            joined = m_indexed[["actual", "predicted"]].join(seg_attr, how="inner")
            for dim in seg_dims:
                for val, sg in joined.groupby(dim, observed=True):
                    if len(sg) < 5 and val != "suspicious_lot_ratio":
                        continue
                    met = valuation_metrics(sg["actual"], sg["predicted"])
                    seg_rows.append({
                        "partition": part_name,
                        "model": mname,
                        "segment_type": dim,
                        "segment_value": str(val),
                        **met,
                    })

    seg_out = pd.DataFrame(seg_rows).sort_values(["partition", "segment_type", "segment_value", "rmsle"])
    seg_out.to_csv(ROOT / "reports" / "segment_errors.csv", index=False)
    seg_out.to_csv(rep_dir / "segment_errors_extended.csv", index=False)

    # 2. Privacy-Safe Hardest Houses (NO street address, NO unmasked BBL/block/lot, cautious causal labels)
    hardest_rows: list[pd.DataFrame] = []
    v22_seg_attr = _assign_extended_segments(meta.loc[v22_long[v22_long["model"] == "gbm"]["transaction_id"].unique()],
                                           X_raw.loc[v22_long[v22_long["model"] == "gbm"]["transaction_id"].unique()],
                                           v22_long[v22_long["model"] == "gbm"].drop_duplicates("transaction_id")["actual"].to_numpy())
    rng = np.random.default_rng(cfg["seed"])
    for mname in ("huber_log_stack_top5", "gbm", "ridge"):
        mdf = v22_long[v22_long["model"] == mname].set_index("transaction_id").copy()
        mdf["abs_dollar_error"] = np.abs(mdf["predicted"] - mdf["actual"])
        mdf["abs_log_error"] = np.abs(np.log1p(np.maximum(mdf["predicted"], 0.0)) - np.log1p(np.maximum(mdf["actual"], 0.0)))
        mdf["signed_pct_error"] = (mdf["predicted"] - mdf["actual"]) / np.maximum(mdf["actual"], 1.0) * 100.0
        mdf = mdf.join(X_raw[["lotarea", "bldgarea", "lotfront", "lotdepth", "unitsres", "yearbuilt", "numfloors"]], how="left")
        mdf = mdf.join(v22_seg_attr[["missing_count", "lot_bbox_ratio", "geometry_flag", "sale_year"]], how="left")

        picks = [
            ("worst_abs_log", mdf.nlargest(15, "abs_log_error")),
            ("worst_abs_usd", mdf.nlargest(15, "abs_dollar_error")),
        ]
        if mname == "huber_log_stack_top5":
            sample_ids = rng.choice(mdf.index.to_numpy(), size=min(30, len(mdf)), replace=False)
            picks.append(("random_sample_seed42", mdf.loc[sample_ids]))
        for reason, blk in picks:
            b = blk.copy()
            b["selection_reason"] = reason
            b["model_inspected"] = mname
            # Cautious driver annotation — never assert unverified distressed/family cause
            drivers = []
            for row in b.itertuples():
                if getattr(row, "geometry_flag", "") == "suspicious_lot_ratio" and getattr(row, "lotfront", 0) > 400:
                    drivers.append("anomalous_pluto_lot_dimension_ratio_possible_source_typo")
                elif row.actual >= 2_000_000 and row.predicted < row.actual * 0.65:
                    drivers.append("luxury_tail_mean_reversion_possible_unobserved_finish_or_site_premium")
                elif row.actual <= 150_000 and row.predicted > row.actual * 2.5:
                    drivers.append("low_price_tail_overprediction_possible_unrecorded_transfer_or_condition")
                else:
                    drivers.append("residual_outlier_or_sample_possible_unobserved_property_condition")
            b["possible_driver"] = drivers
            keep_cols = [
                "model_inspected", "selection_reason", "property_hash", "sale_year",
                "borough_name", "property_type", "price_segment", "actual", "predicted",
                "abs_dollar_error", "abs_log_error", "signed_pct_error",
                "lotarea", "bldgarea", "lotfront", "lotdepth", "unitsres", "yearbuilt", "numfloors",
                "missing_count", "lot_bbox_ratio", "geometry_flag", "possible_driver",
            ]
            hardest_rows.append(b.reset_index()[["transaction_id", *keep_cols]])

    hardest_df = pd.concat(hardest_rows, ignore_index=True).rename(columns={"actual": "actual_usd", "predicted": "predicted_usd"})
    hardest_df.to_csv(ROOT / "reports" / "hardest_houses.csv", index=False)
    hardest_df.to_csv(rep_dir / "hardest_houses.csv", index=False)

    # 3. Investigate lotfront=9170.17 & Box-Cox Extrapolation Safeguards on independent_2022
    train_folds = list(primary_folds(folds))
    tr_22, va_22 = train_folds[-1][2:]
    num_cols = [c for c in X.columns if c not in cats]
    y_tr = y.loc[tr_22].to_numpy(dtype=np.float64)
    y_va = y.loc[va_22].to_numpy(dtype=np.float64)
    yt_bc, lam = boxcox(y_tr)
    cap = float(y_tr.max())
    ridge_alpha = float(params_map["ridge"]["alpha"])

    lot_ratio_all = (X_raw["lotfront"] * X_raw["lotdepth"]) / X_raw["lotarea"].replace(0, np.nan)
    bad_geo_va = [i for i, idx_id in enumerate(va_22) if pd.notna(lot_ratio_all.loc[idx_id]) and (lot_ratio_all.loc[idx_id] > 5.0 or lot_ratio_all.loc[idx_id] < 0.2)]
    susp_pos = list(va_22).index(SUSPICIOUS_TX_ID) if SUSPICIOUS_TX_ID in va_22 else None

    _, a_raw, b_raw = transform_design(X, cats, tr_22, va_22)
    m_ridge_raw = Ridge(solver="lsqr", alpha=ridge_alpha).fit(a_raw, yt_bc)
    p_ridge_uncapped = inv_boxcox(m_ridge_raw.predict(b_raw), lam)
    p_ridge_capped = prediction(m_ridge_raw, b_raw, lam, cap)

    X_mm = bound_numeric_covariates(X, num_cols, tr_22, 0.0, 1.0)
    _, a_mm, b_mm = transform_design(X_mm, cats, tr_22, va_22)
    p_ridge_mm = inv_boxcox(Ridge(solver="lsqr", alpha=ridge_alpha).fit(a_mm, yt_bc).predict(b_mm), lam)

    X_q = bound_numeric_covariates(X, num_cols, tr_22, 0.001, 0.999)
    _, a_q, b_q = transform_design(X_q, cats, tr_22, va_22)
    p_ridge_q = inv_boxcox(Ridge(solver="lsqr", alpha=ridge_alpha).fit(a_q, yt_bc).predict(b_q), lam)

    X_geomask = X.copy()
    bad_mask = (lot_ratio_all > 5.0) | (lot_ratio_all < 0.2)
    X_geomask.loc[bad_mask, ["lotfront", "lotdepth"]] = np.nan
    _, a_gm, b_gm = transform_design(X_geomask, cats, tr_22, va_22)
    p_ridge_gm = inv_boxcox(Ridge(solver="lsqr", alpha=ridge_alpha).fit(a_gm, yt_bc).predict(b_gm), lam)

    # Counterfactual check of lotfront=9170.17 -> NaN vs pluto_26v3=63.0 across ridge, gbm, huber_log_stack_top5
    ens_spec: EnsembleSpec = joblib.load(ROOT / "models" / "nyc" / "phase08" / "selected_ensemble.joblib")
    gbm_cand = joblib.load(CANDIDATES / f"{cache_fingerprint()}_gbm.joblib")
    ridge_cand = joblib.load(CANDIDATES / f"{cache_fingerprint()}_ridge.joblib")
    susp_df = X.loc[[SUSPICIOUS_TX_ID]].copy()
    susp_nan = susp_df.copy(); susp_nan.loc[SUSPICIOUS_TX_ID, "lotfront"] = np.nan
    susp_63 = susp_df.copy(); susp_63.loc[SUSPICIOUS_TX_ID, "lotfront"] = 63.0

    audit_rows = []
    for label, preds in [
        ("ridge_boxcox_uncapped_raw", p_ridge_uncapped),
        ("ridge_boxcox_output_capped_phase07", p_ridge_capped),
        ("ridge_boxcox_train_minmax_uncapped", p_ridge_mm),
        ("ridge_boxcox_p001_p999_uncapped", p_ridge_q),
        ("ridge_boxcox_geom_ratio_masked_uncapped", p_ridge_gm),
        ("single_gbm_raw", v22_long[v22_long["model"] == "gbm"].set_index("transaction_id").loc[va_22, "predicted"].to_numpy()),
        ("huber_log_stack_top5_raw", v22_long[v22_long["model"] == "huber_log_stack_top5"].set_index("transaction_id").loc[va_22, "predicted"].to_numpy()),
    ]:
        met_all = valuation_metrics(y_va, np.maximum(np.nan_to_num(preds, nan=cap, posinf=1e12), 1.0))
        met_bad = valuation_metrics(y_va[bad_geo_va], np.maximum(np.nan_to_num(preds[bad_geo_va], nan=cap, posinf=1e12), 1.0)) if bad_geo_va else {"rmsle": np.nan, "mae": np.nan}
        audit_rows.append({
            "variant": label,
            "val22_rmsle": met_all["rmsle"],
            "val22_r2": met_all["r2"],
            "val22_max_pred_usd": float(np.max(preds)),
            "bad_geom_rows_count": len(bad_geo_va),
            "bad_geom_rmsle": met_bad["rmsle"],
            "bad_geom_mae": met_bad["mae"],
            "row_a76deff_pred_usd": float(preds[susp_pos]) if susp_pos is not None else np.nan,
            "row_a76deff_actual_usd": float(y_va[susp_pos]) if susp_pos is not None else np.nan,
        })
    # Counterfactual sensitivities on SUSPICIOUS_TX_ID
    for cf_name, frame_in in [("raw_9170_17", susp_df), ("masked_nan", susp_nan), ("pluto_26v3_63ft", susp_63)]:
        audit_rows.append({
            "variant": f"counterfactual_row_only_{cf_name}",
            "val22_rmsle": np.nan,
            "val22_r2": np.nan,
            "val22_max_pred_usd": np.nan,
            "bad_geom_rows_count": 1,
            "bad_geom_rmsle": np.nan,
            "bad_geom_mae": float(np.abs(ens_spec.predict_raw(frame_in)[0] - float(y.loc[SUSPICIOUS_TX_ID]))),
            "row_a76deff_pred_usd": float(ens_spec.predict_raw(frame_in)[0]),
            "row_a76deff_actual_usd": float(y.loc[SUSPICIOUS_TX_ID]),
            "ridge_capped_pred_usd": float(ridge_cand.predict(frame_in)[0]),
            "gbm_pred_usd": float(gbm_cand.predict(frame_in)[0]),
        })
    pd.DataFrame(audit_rows).to_csv(rep_dir / "outlier_lotfront_audit.csv", index=False)
    del a_raw, b_raw, a_mm, b_mm, a_q, b_q, a_gm, b_gm
    gc.collect()

    # 4. With vs Without 2019 Verification + Extension (incl gbm, xgboost, catboost, forest, huber_log_stack_top5) & PSI/KS Drift
    ys_excl = folds[(folds["scheme"] == "training_year_sensitivity") & (folds["fold"] == "exclude_2019")]
    ys_splits = {
        "with_2019": (tr_22, va_22),
        "without_2019": (
            ys_excl.loc[ys_excl["assignment"] == "train", "transaction_id"].tolist(),
            ys_excl.loc[ys_excl["assignment"] == "validation", "transaction_id"].tolist(),
        ),
    }
    ext_models = ["ridge", "xgboost", "lightgbm", "catboost", "forest", "gbm"] if profile == "full" else ["ridge", "lightgbm"]
    ys_cache = ROOT / cfg["cache_dir"] / f"temporal_2019_ext_{profile}.parquet"
    if ys_cache.exists() and ys_cache.with_suffix(".sha256").exists() and digest(ys_cache) == ys_cache.with_suffix(".sha256").read_text(encoding="utf-8"):
        ys_pred_df = pd.read_parquet(ys_cache)
    else:
        ys_frames = []
        for arm in ("with_2019", "without_2019"):
            tr_arm, va_arm = ys_splits[arm]
            y_tr_arm = y.loc[tr_arm].to_numpy(dtype=np.float64)
            lbl_arm, pwr_arm = boxcox(y_tr_arm)
            cap_arm = float(y_tr_arm.max())
            _, a_arm, b_arm = transform_design(X, cats, tr_arm, va_arm)
            base_meta_arm = meta.loc[va_arm, ["sale_date", "property_hash", "price_segment", "borough_name", "property_type"]].copy()
            for mname in ext_models:
                est = estimator(mname, dict(params_map[mname]), seed=cfg["seed"]).fit(a_arm, lbl_arm)
                pred_arm = prediction(est, b_arm, pwr_arm, cap_arm)
                ys_frames.append(base_meta_arm.assign(arm=arm, model=mname, actual=y.loc[va_arm].to_numpy(), predicted=pred_arm).reset_index())
                del est
            del a_arm, b_arm
            gc.collect()

        # Also refit huber_log_stack_top5 genuinely WITHOUT 2019 (strictly using 2020 train -> 2021 OOF for stacker!)
        if profile == "full":
            p2020_tr = [i for i in tr_22 if str(meta.loc[i, "sale_date"])[:4] == "2020"]
            p2021_va = [i for i in tr_22 if str(meta.loc[i, "sale_date"])[:4] == "2021"]
            top5_names = ("gbm", "xgboost", "lightgbm", "forest", "catboost")
            y_20 = y.loc[p2020_tr].to_numpy(dtype=np.float64)
            l_20, pw_20 = boxcox(y_20)
            c_20 = float(y_20.max())
            _, a20, b21 = transform_design(X, cats, p2020_tr, p2021_va)
            oof21_cols = {}
            for mname in top5_names:
                est20 = estimator(mname, dict(params_map[mname]), seed=cfg["seed"]).fit(a20, l_20)
                oof21_cols[mname] = prediction(est20, b21, pw_20, c_20)
                del est20
            del a20, b21
            hub_no2019 = HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=1000).fit(
                np.log1p(np.maximum(np.column_stack([oof21_cols[m] for m in top5_names]), 0.0)),
                np.log1p(np.maximum(y.loc[p2021_va].to_numpy(dtype=np.float64), 0.0)),
            )
            cat_tmp = pd.concat(ys_frames, ignore_index=True)
            arm_no19 = cat_tmp[(cat_tmp["arm"] == "without_2019") & (cat_tmp["model"].isin(top5_names))].pivot(index="transaction_id", columns="model", values="predicted").loc[va_22, list(top5_names)]
            pred_ens_no19 = np.maximum(np.expm1(np.clip(hub_no2019.predict(np.log1p(np.maximum(arm_no19.to_numpy(dtype=np.float64), 0.0))), -20.0, 25.0)), 1.0)
            ys_frames.append(meta.loc[va_22, ["sale_date", "property_hash", "price_segment", "borough_name", "property_type"]].assign(
                arm="without_2019", model="huber_log_stack_top5", actual=y.loc[va_22].to_numpy(), predicted=pred_ens_no19
            ).reset_index())
            # Paired with_2019 stacker on exact same va_22 rows
            ys_frames.append(meta.loc[va_22, ["sale_date", "property_hash", "price_segment", "borough_name", "property_type"]].assign(
                arm="with_2019", model="huber_log_stack_top5", actual=y.loc[va_22].to_numpy(),
                predicted=v22_long[v22_long["model"] == "huber_log_stack_top5"].set_index("transaction_id").loc[va_22, "predicted"].to_numpy()
            ).reset_index())

        ys_pred_df = pd.concat(ys_frames, ignore_index=True)
        ys_cache.parent.mkdir(parents=True, exist_ok=True)
        ys_tmp = ys_cache.with_suffix(".tmp")
        ys_pred_df.to_parquet(ys_tmp, index=False)
        ys_tmp.replace(ys_cache)
        ys_cache.with_suffix(".sha256").write_text(digest(ys_cache), encoding="utf-8")

    # Summary & paired comparisons for with_2019 vs without_2019
    ts_rows = []
    for (arm, mname), grp in ys_pred_df.groupby(["arm", "model"]):
        met = valuation_metrics(grp["actual"], grp["predicted"])
        ts_rows.append({"arm": arm, "model": mname, "segment_type": "overall", "segment_value": "all", **met})
        for dim in ("borough_name", "price_segment"):
            for val, sg in grp.groupby(dim, observed=True):
                ts_rows.append({"arm": arm, "model": mname, "segment_type": dim, "segment_value": str(val), **valuation_metrics(sg["actual"], sg["predicted"])})
    pd.DataFrame(ts_rows).to_csv(rep_dir / "temporal_shift_2019_2022.csv", index=False)

    # Paired bootstrap CI (with_2019 vs without_2019) across all models in ys_pred_df
    p_rows = []
    for mname in sorted(ys_pred_df["model"].unique()):
        sub = ys_pred_df[ys_pred_df["model"] == mname].copy()
        sub["partition"] = mname
        sub["model"] = sub["arm"]
        pi = paired_intervals(sub, repetitions=cfg["bootstrap_blocks"] if profile == "full" else 200, seed=cfg["seed"])
        p_rows.append(pi)
    pd.concat(p_rows, ignore_index=True).to_csv(rep_dir / "temporal_2019_paired_extended.csv", index=False)

    # PSI / KS shift across dev years 2019, 2020, 2021 vs 2022 (and 2019 vs 2021)
    dev_all_ids = sorted(set(tr_22) | set(va_22))
    years_all = meta.loc[dev_all_ids, "sale_date"].astype(str).str[:4]
    y2019_ids = [i for i in dev_all_ids if years_all.loc[i] == "2019"]
    y2020_ids = [i for i in dev_all_ids if years_all.loc[i] == "2020"]
    y2021_ids = [i for i in dev_all_ids if years_all.loc[i] == "2021"]
    y2022_ids = list(va_22)
    psi_rows = []
    for base_lbl, base_ids, cur_lbl, cur_ids in [
        ("2019", y2019_ids, "2022", y2022_ids),
        ("2020_2021", y2020_ids + y2021_ids, "2022", y2022_ids),
        ("2019", y2019_ids, "2020_2021", y2020_ids + y2021_ids),
    ]:
        for feat in ["sale_price", "bldgarea", "lotarea", "yearbuilt", "latitude", "longitude", "tract_median_gross_rent", "tract_median_owner_cost"]:
            if feat == "sale_price":
                b_v = y.loc[base_ids].to_numpy(dtype=np.float64)
                c_v = y.loc[cur_ids].to_numpy(dtype=np.float64)
            else:
                b_v = pd.to_numeric(X.loc[base_ids, feat], errors="coerce").to_numpy(dtype=np.float64)
                c_v = pd.to_numeric(X.loc[cur_ids, feat], errors="coerce").to_numpy(dtype=np.float64)
            ks_stat, ks_p = ks_2samp(b_v[np.isfinite(b_v)], c_v[np.isfinite(c_v)])
            psi_rows.append({
                "base_period": base_lbl,
                "compare_period": cur_lbl,
                "variable": feat,
                "psi": _compute_psi(b_v, c_v),
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "base_median": float(np.nanmedian(b_v)),
                "compare_median": float(np.nanmedian(c_v)),
            })
    pd.DataFrame(psi_rows).to_csv(rep_dir / "covariate_drift_psi.csv", index=False)

    # 5. Phase 08 Stacker Coefficient Stability & LightGBM -0.0110 Study + Ensemble vs single_gbm
    top5 = ("gbm", "xgboost", "lightgbm", "forest", "catboost")
    oof_piv = oof_long[oof_long["model"].isin(top5)].pivot(index="transaction_id", columns="model", values="predicted")[list(top5)]
    oof_meta_ref = oof_long[oof_long["model"] == "gbm"].drop_duplicates("transaction_id").set_index("transaction_id").loc[oof_piv.index]
    v22_piv = v22_long[v22_long["model"].isin(top5)].pivot(index="transaction_id", columns="model", values="predicted")[list(top5)]
    v22_act = v22_long[v22_long["model"] == "gbm"].drop_duplicates("transaction_id").set_index("transaction_id").loc[v22_piv.index, "actual"].to_numpy()

    Z_oof = np.log1p(np.maximum(oof_piv.to_numpy(dtype=np.float64), 0.0))
    y_oof_log = np.log1p(np.maximum(oof_meta_ref["actual"].to_numpy(dtype=np.float64), 0.0))
    Z_22 = np.log1p(np.maximum(v22_piv.to_numpy(dtype=np.float64), 0.0))

    # Collinearity & VIF across base OOF log predictions
    corr_mat = np.corrcoef(Z_oof, rowvar=False)
    corr_df = pd.DataFrame(corr_mat, index=top5, columns=top5)
    inv_corr = np.linalg.pinv(corr_mat)
    vif_vals = np.diag(inv_corr)
    pd.DataFrame({"constituent": top5, "vif_log1p_oof": vif_vals}).to_csv(rep_dir / "ensemble_constituent_vif.csv", index=False)
    corr_df.to_csv(rep_dir / "ensemble_constituent_corr.csv")

    stab_rows: list[dict[str, Any]] = []

    def _record_fit(tag: str, kind: str, idx_mask: np.ndarray, cols_used: tuple[str, ...] = top5, learner: str = "huber") -> None:
        col_pos = [top5.index(c) for c in cols_used]
        X_sub_tr = Z_oof[idx_mask][:, col_pos]
        y_sub_tr = y_oof_log[idx_mask]
        if learner == "huber":
            mdl = HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=1000).fit(X_sub_tr, y_sub_tr)
            coefs, intercept = mdl.coef_, float(mdl.intercept_)
            pred22 = np.maximum(np.expm1(np.clip(mdl.predict(Z_22[:, col_pos]), -20.0, 25.0)), 1.0)
        elif learner == "ridge":
            mdl = RidgeCV(alphas=p08_cfg["ridge_alphas"]).fit(X_sub_tr, y_sub_tr)
            coefs, intercept = mdl.coef_, float(mdl.intercept_)
            pred22 = np.maximum(np.expm1(np.clip(mdl.predict(Z_22[:, col_pos]), -20.0, 25.0)), 1.0)
        else:
            raw_m = oof_piv.iloc[idx_mask][list(cols_used)].to_numpy(dtype=np.float64)
            coefs = fit_simplex_weights(raw_m, oof_meta_ref["actual"].iloc[idx_mask].to_numpy(dtype=np.float64), objective="rmsle", scale="log", n_restarts=8, seed=42)
            intercept = 0.0
            pred22 = blend_predictions(v22_piv[list(cols_used)].to_numpy(dtype=np.float64), coefs, scale="log")
        met22 = valuation_metrics(v22_act, pred22)
        row = {"fit_tag": tag, "kind": kind, "learner": learner, "train_rows": int(idx_mask.sum()), "intercept": intercept, "weight_sum": float(np.sum(coefs)), "val22_rmsle": met22["rmsle"], "val22_r2": met22["r2"]}
        for m in top5:
            row[f"coef_{m}"] = float(coefs[cols_used.index(m)]) if m in cols_used else 0.0
        stab_rows.append(row)

    all_mask = np.ones(len(Z_oof), dtype=bool)
    p08_cfg = load_p08_cfg()
    _record_fit("full_oof_huber_top5", "reference", all_mask, top5, "huber")
    _record_fit("full_oof_huber_top4_no_lgbm", "ablate_lgbm", all_mask, ("gbm", "xgboost", "forest", "catboost"), "huber")
    _record_fit("full_oof_ridgecv_top5", "alt_learner", all_mask, top5, "ridge")
    _record_fit("full_oof_simplex_nonneg_top5", "alt_learner", all_mask, top5, "simplex")

    oof_folds_str = oof_meta_ref["fold"].astype(str).to_numpy()
    for f_str in ("1", "2", "3", "4", "5"):
        _record_fit(f"single_fold_{f_str}", "by_fold", oof_folds_str == f_str)
        _record_fit(f"leave_out_fold_{f_str}", "leave_one_fold_out", oof_folds_str != f_str)
    oof_years_str = oof_meta_ref["sale_date"].astype(str).str[:4].to_numpy()
    for yr in ("2020", "2021"):
        _record_fit(f"year_{yr}_only", "by_year", oof_years_str == yr)
    for boro in sorted(oof_meta_ref["borough_name"].astype(str).unique()):
        bm = oof_meta_ref["borough_name"].astype(str).to_numpy() == boro
        if bm.sum() >= 100:
            _record_fit(f"borough_{boro}", "by_borough", bm)

    # Week-block bootstrap stability (100 resamples of HuberRegressor)
    week_codes = pd.to_datetime(oof_meta_ref["sale_date"]).dt.to_period("W").astype(str).to_numpy()
    uniq_weeks = np.unique(week_codes)
    week_groups = [np.flatnonzero(week_codes == w) for w in uniq_weeks]
    n_boot = int(cfg["bootstrap_coeff_resamples"]) if profile == "full" else 25
    boot_coefs = []
    for b in range(n_boot):
        draw_w = rng.integers(0, len(week_groups), size=len(week_groups))
        idx_b = np.concatenate([week_groups[w] for w in draw_w])
        hub_b = HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=1000).fit(Z_oof[idx_b], y_oof_log[idx_b])
        boot_coefs.append({"intercept": float(hub_b.intercept_), **{m: float(hub_b.coef_[i]) for i, m in enumerate(top5)}})
    boot_df = pd.DataFrame(boot_coefs)
    for m in (*top5, "intercept"):
        stab_rows.append({
            "fit_tag": f"week_bootstrap_summary_{m}",
            "kind": "bootstrap_summary",
            "learner": "huber",
            "train_rows": len(Z_oof),
            "intercept": float(boot_df["intercept"].mean()),
            "weight_sum": float(boot_df[list(top5)].sum(axis=1).mean()),
            "val22_rmsle": np.nan,
            "val22_r2": np.nan,
            **{f"coef_{c}": float(boot_df[c].mean()) for c in top5},
            "summary_stat": f"target={m};mean={boot_df[m].mean():.5f};sd={boot_df[m].std():.5f};p05={boot_df[m].quantile(0.05):.5f};p95={boot_df[m].quantile(0.95):.5f};neg_frac={(boot_df[m]<0).mean():.2f}",
        })
    pd.DataFrame(stab_rows).to_csv(rep_dir / "ensemble_stability.csv", index=False)

    # Ensemble vs single_gbm side-by-side comparison (accuracy + size + warm single/batch + cold latency)
    sample_1 = X.loc[va_22[:1]]
    gbm_cand = joblib.load(CANDIDATES / f"{cache_fingerprint()}_gbm.joblib")
    ens_spec = joblib.load(ROOT / "models" / "nyc" / "phase08" / "selected_ensemble.joblib")
    ens_cands = {m: joblib.load(ROOT / artifact_path(ens_spec.model_paths[m])) for m in ens_spec.constituents}
    def _warm_ens_predict(df_in: pd.DataFrame) -> np.ndarray:
        base_f = pd.DataFrame({m: c.predict(df_in) for m, c in ens_cands.items()}, index=df_in.index)
        return ens_spec.predict_from_base(base_f)
    # Warm up
    _ = gbm_cand.predict(sample_1)
    _ = _warm_ens_predict(sample_1)
    t_gbm_1, t_ens_1, t_ens_cold_1 = [], [], []
    for _ in range(100 if profile == "full" else 20):
        s0 = perf_counter(); _ = gbm_cand.predict(sample_1); t_gbm_1.append((perf_counter() - s0) * 1000.0)
        s1 = perf_counter(); _ = _warm_ens_predict(sample_1); t_ens_1.append((perf_counter() - s1) * 1000.0)
    for _ in range(5 if profile == "full" else 2):
        sc = perf_counter(); _ = ens_spec.predict_raw(sample_1); t_ens_cold_1.append((perf_counter() - sc) * 1000.0)
    s0 = perf_counter(); p_gbm_22 = gbm_cand.predict(X.loc[va_22]); t_gbm_batch = perf_counter() - s0
    s1 = perf_counter(); p_ens_22 = _warm_ens_predict(X.loc[va_22]); t_ens_batch = perf_counter() - s1

    top5_total_bytes = sum((CANDIDATES / f"{cache_fingerprint()}_{m}.joblib").stat().st_size for m in top5) + (ROOT / "models" / "nyc" / "phase08" / "selected_ensemble.joblib").stat().st_size
    gbm_bytes = (CANDIDATES / f"{cache_fingerprint()}_gbm.joblib").stat().st_size
    comp_rows = []
    for label, preds_vec, sz_bytes, p50_ms, cold_ms, batch_s, n_comp in [
        ("single_gbm", p_gbm_22, gbm_bytes, float(np.median(t_gbm_1)), np.nan, t_gbm_batch, 1),
        ("huber_log_stack_top5_provisional", p_ens_22, top5_total_bytes, float(np.median(t_ens_1)), float(np.median(t_ens_cold_1)), t_ens_batch, 5),
    ]:
        met = valuation_metrics(y_va, preds_vec)
        comp_rows.append({
            "candidate": label,
            "role_status": "provisional_development_winner" if "huber" in label else "best_single_model",
            "constituents": n_comp,
            "total_serialized_bytes": sz_bytes,
            "total_serialized_mb": round(sz_bytes / (1024 * 1024), 4),
            "warm_single_row_p50_ms": p50_ms,
            "cold_predict_raw_ms": cold_ms,
            "warm_batch_22393_seconds": batch_s,
            **met,
        })
    pd.DataFrame(comp_rows).to_csv(rep_dir / "ensemble_vs_gbm_comparison.csv", index=False)

    # Error & Stability visualization plots (Plot 8 & Plot 9)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sub_b = seg_out[(seg_out["partition"] == "independent_2022") & (seg_out["segment_type"] == "price_segment") & (seg_out["model"].isin(["ridge", "gbm", "catboost", "huber_log_stack_top5"]))]
    if not sub_b.empty:
        piv_s = sub_b.pivot(index="segment_value", columns="model", values="rmsle")
        piv_s.plot(kind="bar", ax=axes[0], width=0.78)
        axes[0].set_title("2022 RMSLE Across Price Quintiles (Q1..Q5)")
        axes[0].set_ylabel("RMSLE")
        axes[0].set_xlabel("Price Segment")
        axes[0].tick_params(axis="x", rotation=0)

    sub_boro = seg_out[(seg_out["partition"] == "independent_2022") & (seg_out["segment_type"] == "borough_name") & (seg_out["model"].isin(["ridge", "gbm", "huber_log_stack_top5"]))]
    if not sub_boro.empty:
        piv_bb = sub_boro.pivot(index="segment_value", columns="model", values="median_bias") / 1e3
        piv_bb.plot(kind="bar", ax=axes[1], width=0.78)
        axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1)
        axes[1].set_title("2022 Median Dollar Bias ($k) by Borough")
        axes[1].set_ylabel("Median Bias ($ Thousands)")
        axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    p8 = fig_dir / "segment_error_heatmap_and_bias.png"
    fig.savefig(p8, dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    b_means = boot_df[list(top5)].mean()
    b_stds = boot_df[list(top5)].std()
    axes[0].bar(list(top5), b_means.to_numpy(), yerr=1.96 * b_stds.to_numpy(), capsize=5, color="slateblue", alpha=0.8)
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Huber Log Stacker Weight Stability (100 Week-Block Bootstraps)")
    axes[0].set_ylabel("Slope Weight (+/- 1.96 SD)")

    ts_all = pd.DataFrame(ts_rows)
    ts_ov = ts_all[ts_all["segment_type"] == "overall"].pivot(index="model", columns="arm", values="rmsle")
    if not ts_ov.empty and {"with_2019", "without_2019"}.issubset(ts_ov.columns):
        delta_19 = (ts_ov["without_2019"] - ts_ov["with_2019"]).sort_values()
        delta_19.plot(kind="barh", ax=axes[1], color="darkcyan")
        axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1)
        axes[1].set_title("Effect of Dropping 2019 on 2022 RMSLE (- = Better w/o 2019)", fontsize=10)
        axes[1].set_xlabel("ΔRMSLE (without_2019 - with_2019)")
    fig.tight_layout()
    p9 = fig_dir / "ensemble_stability_and_shift.png"
    fig.savefig(p9, dpi=140)
    plt.close(fig)

    # Also ensure Plot 7 (ablation_and_selection_curves.png) is created if Analysis A already ran
    plot_ablation_and_selection(rep_dir, fig_dir)

    summary = {
        "phase": "09",
        "analysis": "E_error_provenance_stability",
        "profile": profile,
        "protected_targets_opened": False,
        "segment_rows": len(seg_out),
        "hardest_rows": len(hardest_df),
        "boot_resamples": n_boot,
        "peak_working_set_bytes": peak_working_set_bytes(),
    }
    (rep_dir / "errors_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        print(json.dumps(run_visualization("full"), indent=2))
        print(json.dumps(run_error_analysis("full"), indent=2))
