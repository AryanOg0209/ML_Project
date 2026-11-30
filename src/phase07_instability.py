"""Phase 07 numerical instability, tail-segment, and sensitivity audit."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import inv_boxcox
from scipy.stats import boxcox
from sklearn.linear_model import Ridge

from src.metrics import valuation_metrics
from src.phase05_study import development, normalized
from src.phase06_baseline import primary_folds
from src.phase07_benchmark import CANDIDATES
from src.phase07_models import NAMES
from src.phase07_tuning import CACHE, REPORTS, cache_fingerprint, dense, f32, transform_design


def audit_extreme_predictions(X, y, meta, cats, folds):
    """Inspect all OOF and 2022 predictions for cap/floor activation and covariate triggers."""
    train_folds = list(primary_folds(folds))
    bench_dir = CACHE / cache_fingerprint() / "benchmark"
    records = []
    caps = {str(f): float(y.loc[tr].max()) for _, f, tr, _ in train_folds[:-1]}
    tr22, va22 = train_folds[-1][2:]
    caps["2022"] = float(y.loc[tr22].max())

    for part_name in ("oof", "independent_2022"):
        df = pd.read_parquet(bench_dir / f"{part_name}.parquet")
        for model_name, grp in df.groupby("model"):
            cap_hits = 0
            min_hits = int((grp["predicted"] <= 1e-5).sum())
            worst_row = grp.sort_values("predicted", ascending=False).iloc[0]
            for fold_name, fg in grp.groupby("fold"):
                cap_val = caps[str(fold_name)]
                cap_hits += int(np.isclose(fg["predicted"], cap_val, rtol=1e-7).sum())
            records.append({
                "partition": part_name,
                "model": model_name,
                "rows": len(grp),
                "min_predicted": float(grp["predicted"].min()),
                "max_predicted": float(grp["predicted"].max()),
                "at_train_max_cap": cap_hits,
                "at_lower_floor": min_hits,
                "above_20m_count": int((grp["predicted"] > 20_000_000).sum()),
                "worst_transaction_id": str(worst_row["transaction_id"]),
                "worst_borough": str(worst_row["borough_name"]),
                "worst_price_segment": str(worst_row["price_segment"]),
                "worst_actual_usd": float(worst_row["actual"]),
            })
    return pd.DataFrame(records)


def bound_numeric_covariates(frame: pd.DataFrame, numeric_cols: list[str], train_ids, lower_q: float = 0.0, upper_q: float = 1.0) -> pd.DataFrame:
    """Clip numeric covariates using bounds learned strictly from train_ids."""
    bounded = frame.copy()
    train_slice = frame.loc[train_ids]
    for col in numeric_cols:
        lo = train_slice[col].min() if lower_q == 0.0 else train_slice[col].quantile(lower_q)
        hi = train_slice[col].max() if upper_q == 1.0 else train_slice[col].quantile(upper_q)
        if pd.notna(lo) and pd.notna(hi):
            bounded[col] = bounded[col].clip(lo, hi)
    return bounded


def evaluate_linear_stabilization(X, y, cats, folds):
    """Compare uncapped Box-Cox Ridge extrapolation vs covariate-space stabilization across folds."""
    train_folds = list(primary_folds(folds))
    bench_dir = CACHE / cache_fingerprint() / "benchmark"
    ridge_cand = joblib.load(CANDIDATES / f"{cache_fingerprint()}_ridge.joblib")
    alpha = float(ridge_cand.model.alpha)
    num_cols = [c for c in X.columns if c not in cats]
    rows = []

    oof_df = pd.read_parquet(bench_dir / "oof.parquet")
    d22_df = pd.read_parquet(bench_dir / "independent_2022.parquet")

    oof_preds = {}
    oof_actuals = []
    for part, fold, tr, va in train_folds:
        ytr = y.loc[tr].to_numpy()
        yva = y.loc[va].to_numpy()
        yt_bc, lam = boxcox(ytr)
        yt_log = np.log1p(ytr)

        # 1. Original standardized design (Phase 05/07 common)
        _, a_raw, b_raw = transform_design(X, cats, tr, va)
        m_bc = Ridge(solver="lsqr", alpha=alpha).fit(a_raw, yt_bc)
        p_uncapped_bc = inv_boxcox(m_bc.predict(b_raw), lam)

        # Retrieve capped Phase 07 output
        src_df = d22_df if part == "independent_2022" else oof_df[oof_df.fold.astype(str).eq(str(fold))]
        p_capped_p07 = src_df[src_df.model.eq("ridge")].set_index("transaction_id").loc[va, "predicted"].to_numpy()

        # 2. Covariate bounds [train_min, train_max] and [p001, p999], uncapped inverse
        X_mm = bound_numeric_covariates(X, num_cols, tr, 0.0, 1.0)
        X_q = bound_numeric_covariates(X, num_cols, tr, 0.001, 0.999)

        _, a_mm, b_mm = transform_design(X_mm, cats, tr, va)
        p_mm_uncapped = inv_boxcox(Ridge(solver="lsqr", alpha=alpha).fit(a_mm, yt_bc).predict(b_mm), lam)

        _, a_q, b_q = transform_design(X_q, cats, tr, va)
        p_q_uncapped = inv_boxcox(Ridge(solver="lsqr", alpha=alpha).fit(a_q, yt_bc).predict(b_q), lam)

        # 3. Log1p target + input winsorization, uncapped inverse
        p_log_q_uncapped = np.expm1(np.maximum(Ridge(solver="lsqr", alpha=alpha).fit(a_q, yt_log).predict(b_q), 0.0))

        if part == "oof":
            oof_actuals.append(yva)

        for variant, pred in [
            ("boxcox_uncapped_raw", p_uncapped_bc),
            ("boxcox_output_capped_phase07", p_capped_p07),
            ("boxcox_input_train_minmax_uncapped", p_mm_uncapped),
            ("boxcox_input_p001_p999_uncapped", p_q_uncapped),
            ("log1p_input_p001_p999_uncapped", p_log_q_uncapped),
        ]:
            safe_pred = np.where(np.isfinite(pred), np.maximum(pred, 0.0), 1e12)
            if part == "oof":
                oof_preds.setdefault(variant, []).append(safe_pred)
            met = valuation_metrics(yva, safe_pred)
            rows.append({
                "partition": part,
                "fold": str(fold),
                "variant": variant,
                "alpha": alpha,
                "boxcox_lambda": float(lam),
                "train_max_usd": float(ytr.max()),
                "max_pred_usd": float(np.max(pred)),
                "over_100m_count": int((pred > 100_000_000).sum()),
                **met,
            })

    y_all = np.concatenate(oof_actuals)
    pooled_rows = []
    for variant, chunks in oof_preds.items():
        p_all = np.concatenate(chunks)
        met = valuation_metrics(y_all, p_all)
        pooled_rows.append({
            "partition": "oof",
            "fold": "pooled",
            "variant": variant,
            "alpha": alpha,
            "boxcox_lambda": np.nan,
            "train_max_usd": float(np.max([r["train_max_usd"] for r in rows if r["partition"] == "oof"])),
            "max_pred_usd": float(np.max(p_all)),
            "over_100m_count": int((p_all > 100_000_000).sum()),
            **met,
        })
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(pooled_rows)], ignore_index=True)


def compute_segment_and_sensitivity_tables():
    """Persist Q1/Q5 tail segment errors and pooled pipeline sensitivities."""
    bench_dir = CACHE / cache_fingerprint() / "benchmark"
    oof = pd.read_parquet(bench_dir / "oof.parquet")
    d22 = pd.read_parquet(bench_dir / "independent_2022.parquet")
    seg_rows = []
    for part, df in (("oof", oof), ("independent_2022", d22)):
        for model_name, g in df.groupby("model"):
            for seg, sg in g.groupby("price_segment", observed=True):
                met = valuation_metrics(sg.actual, sg.predicted)
                seg_rows.append({"partition": part, "model": model_name, "price_segment": seg, **met})
    seg_df = pd.DataFrame(seg_rows).sort_values(["partition", "price_segment", "rmsle"])
    seg_df.to_csv(REPORTS / "segment_errors.csv", index=False)

    ps = pd.read_csv(REPORTS / "pipeline_sensitivities.csv")
    ps["w_log"] = ps["rows"] * ps["rmsle"] ** 2
    ps["w_mae"] = ps["rows"] * ps["mae"]
    ps["w_se"] = ps["rows"] * ps["rmse"] ** 2
    sens = (
        ps.groupby(["scheme", "variant", "model"], dropna=False)
        .agg(
            rows=("rows", "sum"),
            w_log=("w_log", "sum"),
            w_mae=("w_mae", "sum"),
            w_se=("w_se", "sum"),
            fit_seconds=("fit_seconds", "sum"),
        )
        .reset_index()
        .assign(
            rmsle=lambda d: np.sqrt(d.w_log / d.rows),
            mae=lambda d: d.w_mae / d.rows,
            rmse=lambda d: np.sqrt(d.w_se / d.rows),
        )
        .drop(columns=["w_log", "w_mae", "w_se"])
    )
    sens.to_csv(REPORTS / "sensitivity_pooled.csv", index=False)
    return seg_df, sens


def run():
    REPORTS.mkdir(parents=True, exist_ok=True)
    X, y, meta, cats, folds = development()
    X = normalized(X, cats)

    extremes = audit_extreme_predictions(X, y, meta, cats, folds)
    extremes.to_csv(REPORTS / "numerical_instability.csv", index=False)

    mitigations = evaluate_linear_stabilization(X, y, cats, folds)
    mitigations.to_csv(REPORTS / "instability_mitigations.csv", index=False)

    seg_df, sens = compute_segment_and_sensitivity_tables()

    print("=== EXTREME PREDICTION AUDIT ===")
    print(extremes[["partition", "model", "max_predicted", "at_train_max_cap", "above_20m_count"]].to_string(index=False))
    print("\n=== RIDGE STABILIZATION (POOLED OOF & INDEPENDENT 2022) ===")
    summary = mitigations[mitigations.fold.isin(["pooled", "2022"])]
    print(summary[["partition", "variant", "max_pred_usd", "over_100m_count", "rmsle", "rmse", "mae", "r2"]].to_string(index=False))


if __name__ == "__main__":
    run()
