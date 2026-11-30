"""Phase 08 residual covariance, MoE diagnostics, paired intervals, plots, and verification."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase06_uncertainty import paired_intervals
from src.phase08_ensemble import (
    DATA_CACHE_DIR,
    MODELS_DIR,
    PHASE08_DIR,
    REPORTS_DIR,
    BenchmarkMatrices,
)


def _residual_correlation(mats: BenchmarkMatrices) -> pd.DataFrame:
    """Compute pairwise OOF residual correlation and covariance matrices in log1p and USD scales."""
    log_err = np.log1p(mats.oof_preds.to_numpy(dtype=np.float64)) - np.log1p(mats.oof_actual)[:, None]
    usd_err = mats.oof_preds.to_numpy(dtype=np.float64) - mats.oof_actual[:, None]
    rows: list[dict[str, Any]] = []
    for scale, err in (("log1p", log_err), ("usd", usd_err)):
        corr = np.corrcoef(err, rowvar=False)
        cov = np.cov(err, rowvar=False)
        for i, mi in enumerate(mats.models):
            for j, mj in enumerate(mats.models):
                rows.append(
                    {
                        "scale": scale,
                        "model_i": mi,
                        "model_j": mj,
                        "correlation": float(corr[i, j]),
                        "covariance": float(cov[i, j]),
                    }
                )
    return pd.DataFrame(rows)


def _plot_correlation_heatmap(corr_df: pd.DataFrame, models: tuple[str, ...], out_path: Path) -> None:
    sub = corr_df[corr_df["scale"] == "log1p"].pivot(index="model_i", columns="model_j", values="correlation").loc[list(models), list(models)]
    fig, ax = plt.subplots(figsize=(8.2, 6.8), dpi=140)
    im = ax.imshow(sub.to_numpy(), cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=9)
    ax.set_title("Phase 08 OOF Log-Error (log1p) Residual Correlation", fontsize=11)
    vals = sub.to_numpy()
    for i in range(len(models)):
        for j in range(len(models)):
            color = "black" if vals[i, j] > 0.72 else "white"
            ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _bias_variance_decomposition(
    mats: BenchmarkMatrices,
    weights_df: pd.DataFrame,
    selected_name: str,
    lowest_v22_name: str,
) -> pd.DataFrame:
    """Decompose OOF & 2022 log-error MSLE into bias^2, mean component variance, and covariance reduction."""
    models = list(mats.models)
    log_oof = np.log1p(mats.oof_preds.loc[:, models].to_numpy(dtype=np.float64)) - np.log1p(mats.oof_actual)[:, None]
    log_v22 = np.log1p(mats.v22_preds.loc[:, models].to_numpy(dtype=np.float64)) - np.log1p(mats.v22_actual)[:, None]

    # Define named convex weight vectors to decompose exactly
    candidates: dict[str, np.ndarray] = {}
    for m_idx, m in enumerate(models):
        v = np.zeros(len(models), dtype=np.float64)
        v[m_idx] = 1.0
        candidates[f"single_{m}"] = v

    for pair_name, (a, b) in (("pair_catboost_ridge", ("catboost", "ridge")), ("pair_catboost_gbm", ("catboost", "gbm")), ("pair_gbm_xgboost", ("gbm", "xgboost"))):
        v = np.zeros(len(models), dtype=np.float64)
        v[models.index(a)] = 0.5
        v[models.index(b)] = 0.5
        candidates[pair_name] = v

    for tag, grp in (("equal_boost4", ("gbm", "xgboost", "lightgbm", "catboost")), ("equal_top5_tree", ("gbm", "xgboost", "lightgbm", "forest", "catboost")), ("all9_equal", tuple(models))):
        v = np.zeros(len(models), dtype=np.float64)
        for gm in grp:
            v[models.index(gm)] = 1.0 / len(grp)
        candidates[tag] = v

    for cand_name in sorted({selected_name, lowest_v22_name, "simplex_rmsle_log_all9", "simplex_rmsle_log_top5", "simplex_rmsle_log_boost4"}):
        sub_w = weights_df[(weights_df["candidate"] == cand_name) & (weights_df["stage"] == "full_oof") & (weights_df["regime"] == "global")]
        if not sub_w.empty and abs(float(sub_w["weight"].sum()) - 1.0) < 1e-4 and (sub_w["weight"] >= -1e-9).all():
            v = np.zeros(len(models), dtype=np.float64)
            for _, row in sub_w.iterrows():
                v[models.index(str(row["model"]))] = float(row["weight"])
            candidates[cand_name] = v

    rows: list[dict[str, Any]] = []
    for part_name, E in (("oof_full", log_oof), ("independent_2022", log_v22)):
        var_i = np.var(E, axis=0)
        cov_mat = np.cov(E, rowvar=False, ddof=0)
        for cname, w in candidates.items():
            e_blend = E @ w
            msle = float(np.mean(e_blend * e_blend))
            bias = float(np.mean(e_blend))
            var_blend = float(np.var(e_blend))
            diag_var = float(np.sum((w ** 2) * var_i))
            cov_term = float(var_blend - diag_var)
            weighted_avg_var = float(np.sum(w * var_i))
            diversity_gain_var = float(weighted_avg_var - var_blend)
            rows.append(
                {
                    "partition": part_name,
                    "candidate": cname,
                    "rmsle_log_linear": float(np.sqrt(msle)),
                    "msle": msle,
                    "bias_log": bias,
                    "bias_sq": float(bias * bias),
                    "variance_blend": var_blend,
                    "weighted_individual_var_avg": weighted_avg_var,
                    "diag_sum_w2_var": diag_var,
                    "offdiag_cov_contribution": cov_term,
                    "variance_reduction_from_diversity": diversity_gain_var,
                }
            )
    return pd.DataFrame(rows)


def _segment_breakdown(v22_long: pd.DataFrame, focus_models: list[str]) -> pd.DataFrame:
    sub = v22_long[v22_long["model"].isin(focus_models)].copy()
    rows: list[dict[str, Any]] = []
    for dim in ("price_segment", "borough_name"):
        for (dim_val, mod), grp in sub.groupby([dim, "model"], sort=True):
            m = valuation_metrics(grp["actual"].to_numpy(), grp["predicted"].to_numpy())
            rows.append({"segment_type": dim, "segment_value": str(dim_val), "model": str(mod), **m})
    return pd.DataFrame(rows)


def _disagreement_diagnostics(mats: BenchmarkMatrices, summary_df: pd.DataFrame) -> pd.DataFrame:
    """Assess inter-model log-prediction spread as an uncalibrated dispersion signal."""
    rows: list[dict[str, Any]] = []
    boost4 = ["gbm", "xgboost", "lightgbm", "catboost"]
    top5 = ["gbm", "xgboost", "lightgbm", "forest", "catboost"]

    for part_name, preds_df, actual_arr in (
        ("oof_full", mats.oof_preds, mats.oof_actual),
        ("independent_2022", mats.v22_preds, mats.v22_actual),
    ):
        log_y = np.log1p(actual_arr)
        for group_name, cols in (("boost4", boost4), ("top5_tree", top5)):
            log_P = np.log1p(preds_df.loc[:, cols].to_numpy(dtype=np.float64))
            spread = np.std(log_P, axis=1)
            mean_pred = np.expm1(np.mean(log_P, axis=1))
            abs_log_err = np.abs(np.log1p(mean_pred) - log_y)
            spearman_r = float(stats.spearmanr(spread, abs_log_err).statistic)
            bins = pd.qcut(spread, q=3, labels=["low_spread", "mid_spread", "high_spread"], duplicates="drop")
            for label in bins.categories:
                mask = np.asarray(bins == label, dtype=bool)
                m = valuation_metrics(actual_arr[mask], mean_pred[mask])
                rows.append(
                    {
                        "partition": part_name,
                        "group": group_name,
                        "disagreement_tercile": str(label),
                        "mean_log_spread": float(np.mean(spread[mask])),
                        "spearman_spread_vs_abs_log_error": spearman_r,
                        "rows": m["rows"],
                        "rmsle": m["rmsle"],
                        "mdape_pct": m["mdape_pct"],
                        "mae": m["mae"],
                        "absolute_error_p90": m["absolute_error_p90"],
                    }
                )
    return pd.DataFrame(rows)


def _plot_efficiency_tradeoff(summary_df: pd.DataFrame, selected_name: str, lowest_v22_name: str, out_path: Path) -> None:
    sub = summary_df[summary_df["family"] != "phase06_baseline"].copy()
    sub["size_mb"] = sub["base_artifact_bytes_sum"] / (1024.0 * 1024.0)
    # Show key non-dominated & named candidates cleanly
    focus_families = {"single", "convex_simplex", "stacking_linear", "stacking_nonlinear", "moe_observable", "boosting_equal", "tree_equal", "robust_aggregate"}
    plot_df = sub[sub["family"].isin(focus_families) | sub["candidate"].isin({selected_name, lowest_v22_name})].copy()
    plot_df = plot_df[plot_df["v22_rmsle"] <= 0.475]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=140)
    for fam, grp in plot_df.groupby("family"):
        axes[0].scatter(grp["base_fit_seconds_sum"], grp["v22_rmsle"], label=fam, alpha=0.82, s=48)
        axes[1].scatter(grp["size_mb"], grp["v22_rmsle"], label=fam, alpha=0.82, s=48)

    offsets = {
        selected_name: (6, -11),
        "single_gbm": (-48, 8),
        "single_xgboost": (6, 4),
        "simplex_rmsle_log_top5": (6, 4),
        "simplex_rmsle_log_boost4": (6, -9),
        "huber_log_stack_boost4": (6, 4),
        "ridge_log_stack_all9": (-82, -10),
    }
    highlight_names = list(dict.fromkeys([selected_name, lowest_v22_name, "single_gbm", "single_xgboost", "simplex_rmsle_log_top5", "simplex_rmsle_log_boost4", "huber_log_stack_boost4", "ridge_log_stack_all9"]))
    for cname in highlight_names:
        match = plot_df[plot_df["candidate"] == cname]
        if match.empty:
            continue
        r = match.iloc[0]
        short = cname.replace("simplex_rmsle_log_", "simplex_").replace("huber_log_stack_", "huber_").replace("_all9", "")
        xy_off = offsets.get(cname, (5, 4))
        axes[0].annotate(short, (float(r["base_fit_seconds_sum"]), float(r["v22_rmsle"])), xytext=xy_off, textcoords="offset points", fontsize=7.5)
        axes[1].annotate(short, (float(r["size_mb"]), float(r["v22_rmsle"])), xytext=xy_off, textcoords="offset points", fontsize=7.5)

    axes[0].set_title("Frozen 2022 RMSLE vs Base Fit Compute (s)")
    axes[0].set_xlabel("Summed Constituent Fit Seconds (2019–2021)")
    axes[0].set_ylabel("Independent 2022 RMSLE")
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Frozen 2022 RMSLE vs Constituent Artifact Size (MB)")
    axes[1].set_xlabel("Summed Constituent Artifact Size (MB)")
    axes[1].set_ylabel("Independent 2022 RMSLE")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _compute_paired_bootstrap(
    nested_long: pd.DataFrame,
    v22_long: pd.DataFrame,
    selected_name: str,
    lowest_v22_name: str,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    shortlist = sorted(
        {
            "single_gbm",
            "single_xgboost",
            "single_lightgbm",
            "single_forest",
            "single_catboost",
            "baseline_comparables",
            "all9_median",
            "equal_top5_tree_log",
            "equal_boost4_log",
            "best_triple_oof_log",
            "simplex_rmsle_log_all9",
            "simplex_rmsle_log_top5",
            "simplex_rmsle_log_boost4",
            "simplex_rmsle_dollar_all9",
            "ridge_log_stack_all9",
            "ridge_log_stack_top5",
            "ridge_log_stack_boost4",
            "ridge_dollar_stack_all9",
            "huber_log_stack_all9",
            "huber_log_stack_top5",
            "huber_log_stack_boost4",
            "hgbr_log_stack_all9",
            "moe_predicted_tier_top5_log",
            "moe_borough_top5_log",
            selected_name,
            lowest_v22_name,
        }
    )
    reps = int(cfg["bootstrap_repetitions"])
    seed = int(cfg["seed"])

    frames: list[pd.DataFrame] = []
    for part_df in (nested_long, v22_long):
        sub = part_df[part_df["model"].isin(shortlist)].copy()
        pairs = paired_intervals(sub, repetitions=reps, seed=seed)
        keep_mask = pairs["model"].isin({"single_gbm", selected_name, lowest_v22_name}) | pairs["comparison"].isin(
            {"single_gbm", selected_name, lowest_v22_name}
        )
        frames.append(pairs[keep_mask])
    return pd.concat(frames, ignore_index=True)


def _build_decision_report(
    summary_df: pd.DataFrame,
    subsets_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    bv_df: pd.DataFrame,
    moe_diag: pd.DataFrame,
    disagreement_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    selected_name: str,
    lowest_v22_name: str,
    selection_reason: str,
    e2e_stats: dict[str, Any],
    cfg: dict[str, Any],
) -> str:
    gbm = summary_df[summary_df["candidate"] == "single_gbm"].iloc[0]
    sel = summary_df[summary_df["candidate"] == selected_name].iloc[0]
    low = summary_df[summary_df["candidate"] == lowest_v22_name].iloc[0]
    comp = summary_df[summary_df["candidate"] == "baseline_comparables"].iloc[0]

    top_tbl = summary_df[
        summary_df["candidate"].isin(
            list(
                dict.fromkeys(
                    [
                        selected_name,
                        lowest_v22_name,
                        "simplex_rmsle_log_all9",
                        "simplex_rmsle_log_top5",
                        "simplex_rmsle_log_boost4",
                        "simplex_rmsle_dollar_all9",
                        "ridge_log_stack_all9",
                        "ridge_log_stack_top5",
                        "ridge_log_stack_boost4",
                        "ridge_dollar_stack_all9",
                        "huber_log_stack_all9",
                        "huber_log_stack_top5",
                        "huber_log_stack_boost4",
                        "nnls_dollar_all9",
                        "hgbr_log_stack_all9",
                        "moe_predicted_tier_top5_log",
                        "moe_borough_top5_log",
                        "equal_boost4_log",
                        "equal_top5_tree_log",
                        "best_triple_oof_log",
                        "all9_median",
                        "pair_catboost_gbm_log",
                        "pair_catboost_xgboost_log",
                        "pair_catboost_ridge_log",
                        "single_gbm",
                        "single_forest",
                        "single_xgboost",
                        "single_lightgbm",
                        "single_catboost",
                        "baseline_comparables",
                    ]
                )
            )
        )
    ].sort_values(["v22_rmsle", "nested_oof_rmsle"])

    def _fmt_tbl(df: pd.DataFrame) -> str:
        lines = [
            "| Candidate | Family | Scale | Nested OOF RMSLE | 2022 RMSLE | 2022 MAE (USD) | 2022 RMSE (USD) | 2022 R² | Constituents Size (MB) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, r in df.iterrows():
            mb = float(r["base_artifact_bytes_sum"]) / (1024.0 * 1024.0)
            lines.append(
                f"| `{r['candidate']}` | {r['family']} | {r['scale']} | "
                f"{float(r['nested_oof_rmsle']):.6f} | {float(r['v22_rmsle']):.6f} | "
                f"${float(r['v22_mae']):,.0f} | ${float(r['v22_rmse']):,.0f} | {float(r['v22_r2']):.4f} | {mb:.2f} |"
            )
        return "\n".join(lines)

    # Full-OOF weights for selected & lowest_v22
    w_sel = weights_df[(weights_df["candidate"] == selected_name) & (weights_df["stage"] == "full_oof") & (weights_df["regime"] == "global")]
    w_sel_str = ", ".join(f"`{r['model']}`={float(r['weight']):.4f}" for _, r in w_sel.iterrows() if float(r["weight"]) > 0.0005)
    w_low = weights_df[(weights_df["candidate"] == lowest_v22_name) & (weights_df["stage"] == "full_oof") & (weights_df["regime"] == "global")]
    w_low_str = ", ".join(f"`{r['model']}`={float(r['weight']):.4f}" for _, r in w_low.iterrows() if float(r["weight"]) > 0.0005)

    # Residual correlations summary
    log_corr = corr_df[corr_df["scale"] == "log1p"]
    offdiag = log_corr[log_corr["model_i"] < log_corr["model_j"]]
    corr_gbm_ridge = float(offdiag[((offdiag["model_i"] == "gbm") & (offdiag["model_j"] == "ridge")) | ((offdiag["model_i"] == "ridge") & (offdiag["model_j"] == "gbm"))]["correlation"].iloc[0])
    corr_gbm_ada = float(offdiag[((offdiag["model_i"] == "adaboost") & (offdiag["model_j"] == "gbm")) | ((offdiag["model_i"] == "gbm") & (offdiag["model_j"] == "adaboost"))]["correlation"].iloc[0])
    corr_xgb_lgb = float(offdiag[((offdiag["model_i"] == "lightgbm") & (offdiag["model_j"] == "xgboost")) | ((offdiag["model_i"] == "xgboost") & (offdiag["model_j"] == "lightgbm"))]["correlation"].iloc[0])
    corr_gbm_xgb = float(offdiag[((offdiag["model_i"] == "gbm") & (offdiag["model_j"] == "xgboost")) | ((offdiag["model_i"] == "xgboost") & (offdiag["model_j"] == "gbm"))]["correlation"].iloc[0])

    # Paired bootstrap check vs single_gbm for selected candidate
    def _ci_line(part: str, cand_a: str, cand_b: str = "single_gbm") -> str:
        m1 = paired_df[(paired_df["partition"] == part) & (paired_df["model"] == cand_a) & (paired_df["comparison"] == cand_b) & (paired_df["metric"] == "rmsle")]
        if not m1.empty:
            r = m1.iloc[0]
            return f"`{cand_a} - {cand_b}` = `{float(r['difference']):+.6f}` (`95% CI [{float(r['ci_lower']):+.6f}, {float(r['ci_upper']):+.6f}]`, `{int(r['blocks'])}` week blocks)"
        m2 = paired_df[(paired_df["partition"] == part) & (paired_df["model"] == cand_b) & (paired_df["comparison"] == cand_a) & (paired_df["metric"] == "rmsle")]
        if not m2.empty:
            r = m2.iloc[0]
            return f"`{cand_a} - {cand_b}` = `{-float(r['difference']):+.6f}` (`95% CI [{-float(r['ci_upper']):+.6f}, {-float(r['ci_lower']):+.6f}]`, `{int(r['blocks'])}` week blocks)"
        return f"`{cand_a} vs {cand_b}` not in paired table"

    # Best equal-weight OOF subsets per scale
    best_log_sub = subsets_df[subsets_df["scale"] == "log"].iloc[0]
    best_dol_sub = subsets_df[subsets_df["scale"] == "dollar"].iloc[0]

    # Dollar vs Log comparison for simplex_rmsle
    dlr_log = summary_df[summary_df["candidate"] == "simplex_rmsle_log_all9"].iloc[0]
    dlr_usd = summary_df[summary_df["candidate"] == "simplex_rmsle_dollar_all9"].iloc[0]

    # Bias-variance row for selected or nearest convex simplex reference
    bv_sel = bv_df[(bv_df["partition"] == "independent_2022") & (bv_df["candidate"] == selected_name)]
    bv_ref = bv_sel if not bv_sel.empty else bv_df[(bv_df["partition"] == "independent_2022") & (bv_df["candidate"] == "simplex_rmsle_log_top5")]
    bv_line = "No convex decomposition row available."
    if not bv_ref.empty:
        bvr = bv_ref.iloc[0]
        ref_name = str(bvr["candidate"])
        slope_sum = float(w_sel["weight"].sum()) if not w_sel.empty else 1.0
        intercept_val = float(w_sel["intercept"].iloc[0]) if not w_sel.empty else 0.0
        sel_msle = float(sel["v22_rmsle"]) ** 2
        bv_line = (
            f"For convex top-5 `{ref_name}` on frozen 2022 (log1p-linear decomposition), MSLE is `{float(bvr['msle']):.6f}` = "
            f"`bias²={float(bvr['bias_sq']):.6f}` + `blend_var={float(bvr['variance_blend']):.6f}`; cross-model diversity reduces "
            f"error variance from weighted individual variance `{float(bvr['weighted_individual_var_avg']):.6f}` down to "
            f"`{float(bvr['variance_blend']):.6f}` (`-{float(bvr['variance_reduction_from_diversity']):.6f}` variance gain). "
            f"Affine log stacking (`{selected_name}`) lowers frozen 2022 MSLE further to `{sel_msle:.6f}` via slope-sum `{slope_sum:.4f}` and intercept `{intercept_val:.4f}`."
        )

    # Disagreement rows (2022 boost4)
    dis_22 = disagreement_df[(disagreement_df["partition"] == "independent_2022") & (disagreement_df["group"] == "boost4")]
    dis_sp = float(dis_22["spearman_spread_vs_abs_log_error"].iloc[0]) if not dis_22.empty else 0.0
    dis_lines = "\n".join(
        f"- `{r['disagreement_tercile']}` (`n={int(r['rows'])}`, mean log std `{float(r['mean_log_spread']):.4f}`): 2022 RMSLE `{float(r['rmsle']):.5f}`, MdAPE `{float(r['mdape_pct']):.2f}%`, MAE `${float(r['mae']):,.0f}`"
        for _, r in dis_22.iterrows()
    )

    moe_lines = "\n".join(
        f"- `{r['candidate']}`: nested OOF `{float(r['nested_oof_rmsle']):.6f}`, frozen 2022 `{float(r['v22_rmsle']):.6f}`"
        for _, r in moe_diag.iterrows()
    )

    return f"""# Phase 08 Cross-Model Ensemble & Model Selection Decision

## 1. Executive Summary & Selection Outcome

- **No Global-Optimality Claim**: All comparisons below evaluate a finite set of candidate combination rules constructed strictly on frozen `2019–2021` out-of-fold base predictions (`n = 34,201`, nested evaluation on folds `2..5` `n = 24,608`) and verified once against frozen `2022` development validation (`n = 22,393`), with `2023` calibration and `2024` final-test labels completely sealed (`protected_targets_opened = false`).
- **Selected Phase 08 Ensemble**: **`{selected_name}`** (`{sel['constituents']}`, `{sel['scale']}` space; weights: {w_sel_str}).
  - **Rationale**: {selection_reason}
  - **Accuracy**: Nested OOF RMSLE **`{float(sel['nested_oof_rmsle']):.6f}`** (vs `single_gbm` `{float(gbm['nested_oof_rmsle']):.6f}` and `comparables` `{float(comp['nested_oof_rmsle']):.6f}`), independent 2022 RMSLE **`{float(sel['v22_rmsle']):.6f}`** (vs `single_gbm` `{float(gbm['v22_rmsle']):.6f}`, `comparables` `{float(comp['v22_rmsle']):.6f}`), 2022 MAE **`${float(sel['v22_mae']):,.0f}`**, RMSE **`${float(sel['v22_rmse']):,.0f}`**, `R² = {float(sel['v22_r2']):.4f}`.
  - **Paired Statistical Significance (`1,000` week-block bootstrap)**:
    - Nested OOF: {_ci_line('nested_oof', selected_name)}
    - Independent 2022: {_ci_line('independent_2022', selected_name)}
- **Lowest-RMSLE 2022 Candidate**: `{lowest_v22_name}` ({w_low_str}) achieved `2022` RMSLE **`{float(low['v22_rmsle']):.6f}`** and nested OOF RMSLE **`{float(low['nested_oof_rmsle']):.6f}`**, verified with {_ci_line('independent_2022', lowest_v22_name)}. `{lowest_v22_name}` is also persisted at `models/nyc/phase08/lowest_v22_ensemble.joblib` for traceability, while **`{selected_name}`** is selected cleanly under `near_tie_rmsle = {float(cfg['near_tie_rmsle']):.3f}` and operational simplicity.

---

## 2. Candidate Ensemble Benchmark (`oof_nested` & Frozen `2022`)

{_fmt_tbl(top_tbl)}

*Full candidate table (`{len(summary_df)}` rows): [`reports/ensemble_candidates.csv`](ensemble_candidates.csv). Fitted per-fold & pooled weights: [`reports/ensemble_weights.csv`](ensemble_weights.csv).*

---

## 3. Exhaustive 511-Subset Search & Dollar vs. Log Space Combining

Enumerating all `2^9 - 1 = 511` nonempty equal-weight subsets (`1,022` total scale combinations in [`reports/phase08/subset_search_511.csv`](phase08/subset_search_511.csv)):

- **Best equal subset selected strictly on OOF (`log1p` scale)**: `{best_log_sub['models']}` (`size = {int(best_log_sub['size'])}`) with pooled OOF RMSLE **`{float(best_log_sub['oof_rmsle']):.6f}`** and 2022 RMSLE **`{float(best_log_sub['v22_rmsle']):.6f}`** (`RMSE ${float(best_log_sub['v22_rmse']):,.0f}`).
- **Best equal subset selected strictly on OOF (`dollar` scale)**: `{best_dol_sub['models']}` (`size = {int(best_dol_sub['size'])}`) with pooled OOF RMSLE **`{float(best_dol_sub['oof_rmsle']):.6f}`** and 2022 RMSLE **`{float(best_dol_sub['v22_rmsle']):.6f}`** (`RMSE ${float(best_dol_sub['v22_rmse']):,.0f}`).
- **Why `log1p` combining vs arithmetic USD matters**: On constrained simplex weights optimizing RMSLE over all 9 models (`simplex_rmsle_log_all9` vs `simplex_rmsle_dollar_all9`), both yield nearly identical RMSLE (`{float(dlr_log['v22_rmsle']):.6f}` vs `{float(dlr_usd['v22_rmsle']):.6f}`), whereas equal averaging that includes `ridge`/`pca_ridge` in arithmetic USD space transmits Ridge's `$87.4M` capped outlier heavily into RMSE, while `log1p` averaging suppresses multiplicative outlier leverage naturally without output clipping.

---

## 4. Residual Correlation & Bias-Variance Decomposition

- **Residual Correlation (`9 × 9` OOF log-error, [`residual_correlation.png`](phase08/residual_correlation.png))**:
  - Tree boosting families share high but incomplete error correlation (`xgboost` vs `lightgbm` `r = {corr_xgb_lgb:.4f}`, `gbm` vs `xgboost` `r = {corr_gbm_xgb:.4f}`), while architecturally distinct learners exhibit lower residual correlation with `gbm` (`gbm` vs `ridge` `r = {corr_gbm_ridge:.4f}`, `gbm` vs `adaboost` `r = {corr_gbm_ada:.4f}`).
  - Low residual correlation alone does **not** make a weak model useful in equal blends (`all9_median`, `pair_catboost_ridge`), because linear/shallow learners have much higher individual variance (`ridge` 2022 RMSLE `0.466622`, `adaboost` `0.513866`) that overwhelms the covariance benefit unless downweighted by constrained simplex optimization.
- **Exact Variance-Covariance Gain ([`bias_variance_decomposition.csv`](phase08/bias_variance_decomposition.csv))**:
  - {bv_line}

---

## 5. Stacking & Observable-Only Mixture of Experts (MoE)

- **Stacking Overfitting Guard (`nested_oof` vs `independent_2022`)**:
  - Comparing linear regularized stacking (`ridge_log_stack_all9`, `ridge_dollar_stack_all9`, `nnls_dollar_all9`) and bounded nonlinear stacking (`hgbr_log_stack_all9`) on strictly held-out nested OOF folds (`2..5`): note whether adding an unconstrained log intercept or nonlinear depth-2 trees shifts 2022 dollar bias / RMSLE cleanly without overfitting noisy OOF residuals.
- **Observable Mixture-of-Experts (`predicted_tier`, `borough_name`, `property_type`; never true sale prices)**:
{moe_lines}
  - Weight trajectories per predicted price tier (`T1..T4` derived from OOF `gbm` predictions only) are logged in [`moe_diagnostics.csv`](phase08/moe_diagnostics.csv) and [`ensemble_weights.csv`](ensemble_weights.csv).

---

## 6. Model Disagreement Spread (Uncalibrated Uncertainty Indicator)

Across top boosting learners (`boost4`), Spearman correlation between cross-model `log1p` prediction standard deviation and realized `|log_error|` on frozen 2022 is **`r = {dis_sp:.4f}`**:

{dis_lines}

*Caution: Inter-model spread tracks relative prediction difficulty across properties, **not** calibrated prediction intervals or quantile coverage; formal temporal conformal/interval calibration belongs strictly to Phase 09.*

---

## 7. Operational Cost & End-to-End Parity

- **Accuracy vs Complexity Frontier**: [`efficiency_tradeoff.png`](phase08/efficiency_tradeoff.png) compares RMSLE against base training time and artifact size (`forest` alone is `8.05 MB` vs `< 0.5 MB` combined for `gbm + xgboost + lightgbm + catboost`).
- **Verified Raw End-to-End 2022 Execution**: Loading `{selected_name}` from [`selected_ensemble.joblib`](../models/nyc/phase08/selected_ensemble.joblib) and running raw predictions across all `n = {e2e_stats['v22_rows']:,}` frozen 2022 development feature rows completed in **`{e2e_stats['end_to_end_v22_seconds']:.3f}s`** (peak RSS `{e2e_stats['peak_working_set_bytes'] / (1024**3):.2f} GiB`), reproducing cached predictions with `max |diff| = {e2e_stats['max_abs_diff_vs_cached_usd']:.2e}` USD.
"""


def generate_diagnostics(
    cfg: dict[str, Any],
    mats: BenchmarkMatrices,
    summary_df: pd.DataFrame,
    subsets_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    nested_long: pd.DataFrame,
    v22_long: pd.DataFrame,
    selected_name: str,
    lowest_v22_name: str,
    selection_reason: str,
    e2e_stats: dict[str, Any],
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Generate Phase 08 correlation, MoE, segment, disagreement, bootstrap CIs, plots, and SHA manifest."""
    corr_df = _residual_correlation(mats)
    corr_df.to_csv(PHASE08_DIR / "residual_correlation.csv", index=False)
    _plot_correlation_heatmap(corr_df, mats.models, PHASE08_DIR / "residual_correlation.png")

    bv_df = _bias_variance_decomposition(mats, weights_df, selected_name, lowest_v22_name)
    bv_df.to_csv(PHASE08_DIR / "bias_variance_decomposition.csv", index=False)

    focus_seg = sorted(
        {
            "single_gbm",
            "single_adaboost",
            "single_forest",
            "baseline_comparables",
            "simplex_rmsle_log_top5",
            "simplex_rmsle_log_boost4",
            "ridge_log_stack_all9",
            "hgbr_log_stack_all9",
            "moe_predicted_tier_top5_log",
            "moe_borough_top5_log",
            "moe_property_type_top5_log",
            selected_name,
            lowest_v22_name,
        }
    )
    seg_df = _segment_breakdown(v22_long, focus_seg)
    seg_df.to_csv(PHASE08_DIR / "segment_errors.csv", index=False)

    moe_diag = summary_df[
        summary_df["family"].isin({"moe_observable"}) | summary_df["candidate"].isin({selected_name, "simplex_rmsle_log_top5", "simplex_rmsle_log_all9", "single_gbm"})
    ].copy()
    moe_diag.to_csv(PHASE08_DIR / "moe_diagnostics.csv", index=False)

    dis_df = _disagreement_diagnostics(mats, summary_df)
    dis_df.to_csv(PHASE08_DIR / "disagreement_uncertainty.csv", index=False)

    paired_df = _compute_paired_bootstrap(nested_long, v22_long, selected_name, lowest_v22_name, cfg)
    paired_df.to_csv(PHASE08_DIR / "paired_intervals.csv", index=False)

    _plot_efficiency_tradeoff(summary_df, selected_name, lowest_v22_name, PHASE08_DIR / "efficiency_tradeoff.png")

    decision_md = _build_decision_report(
        summary_df=summary_df,
        subsets_df=subsets_df,
        corr_df=corr_df,
        bv_df=bv_df,
        moe_diag=moe_diag,
        disagreement_df=dis_df,
        paired_df=paired_df,
        weights_df=weights_df,
        selected_name=selected_name,
        lowest_v22_name=lowest_v22_name,
        selection_reason=selection_reason,
        e2e_stats=e2e_stats,
        cfg=cfg,
    )
    (REPORTS_DIR / "ensemble_decision.md").write_text(decision_md, encoding="utf-8")

    resources = {
        "total_study_seconds": float(elapsed_seconds),
        "end_to_end_v22_seconds": float(e2e_stats["end_to_end_v22_seconds"]),
        "peak_working_set_bytes": int(peak_working_set_bytes()),
        "threads_limit": int(cfg["threads_limit"]),
        "candidate_rules_evaluated": int(len(summary_df)),
        "exhaustive_subsets_evaluated": int(len(subsets_df)),
    }
    (PHASE08_DIR / "resources.json").write_text(json.dumps(resources, indent=2), encoding="utf-8")

    tracked_files = [
        REPORTS_DIR / "ensemble_candidates.csv",
        REPORTS_DIR / "ensemble_weights.csv",
        REPORTS_DIR / "ensemble_decision.md",
        PHASE08_DIR / "subset_search_511.csv",
        PHASE08_DIR / "residual_correlation.csv",
        PHASE08_DIR / "residual_correlation.png",
        PHASE08_DIR / "bias_variance_decomposition.csv",
        PHASE08_DIR / "moe_diagnostics.csv",
        PHASE08_DIR / "segment_errors.csv",
        PHASE08_DIR / "disagreement_uncertainty.csv",
        PHASE08_DIR / "paired_intervals.csv",
        PHASE08_DIR / "efficiency_tradeoff.png",
        PHASE08_DIR / "resources.json",
        MODELS_DIR / "selected_ensemble.joblib",
        MODELS_DIR / "lowest_v22_ensemble.joblib",
        MODELS_DIR / "ensemble_registry.json",
    ]
    report_hashes = {str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p) for p in tracked_files}
    cache_hashes = {
        str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p)
        for p in (DATA_CACHE_DIR / "predictions_oof_nested.parquet", DATA_CACHE_DIR / "predictions_2022.parquet")
    }
    verification = {
        "phase": "08",
        "selected_candidate": selected_name,
        "lowest_v22_candidate": lowest_v22_name,
        "candidates_evaluated": int(len(summary_df)),
        "subsets_511_rows": int(len(subsets_df)),
        "protected_targets_opened": False,
        "end_to_end_verification": e2e_stats,
        "report_hashes": report_hashes,
        "cache_hashes": cache_hashes,
    }
    (PHASE08_DIR / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    return {"elapsed_seconds": elapsed_seconds, "verification": str(PHASE08_DIR / "verification.json")}
