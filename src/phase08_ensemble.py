"""Phase 08 cross-model ensemble optimization, stacking, and Mixture-of-Experts."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge, RidgeCV

from src.metrics import valuation_metrics
from src.model_resources import peak_working_set_bytes
from src.phase03_clean import digest
from src.phase05_study import development
from src.phase07_pipeline import ValuationCandidate

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "phase08_ensemble.json"
MODELS_DIR = ROOT / "models" / "nyc" / "phase08"
DATA_CACHE_DIR = ROOT / "data" / "processed" / "nyc" / "phase08"
REPORTS_DIR = ROOT / "reports"
PHASE08_DIR = ROOT / "reports" / "phase08"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load frozen Phase 08 ensemble configuration JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def _clip_positive(values: np.ndarray, floor: float = 1.0, ceiling: float | None = None) -> np.ndarray:
    out = np.maximum(np.asarray(values, dtype=np.float64), float(floor))
    if ceiling is not None:
        out = np.minimum(out, float(ceiling))
    return out


def blend_predictions(matrix: np.ndarray, weights: np.ndarray, scale: str = "log", floor: float = 1.0) -> np.ndarray:
    """Combine base prediction columns in arithmetic dollar or log1p space."""
    X = np.asarray(matrix, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if X.ndim != 2 or w.ndim != 1 or X.shape[1] != w.shape[0]:
        raise ValueError(f"Incompatible shapes for blend: matrix={X.shape}, weights={w.shape}")
    if scale == "dollar":
        return _clip_positive(X @ w, floor=floor)
    if scale == "log":
        log_pred = np.log1p(np.maximum(X, 0.0)) @ w
        return _clip_positive(np.expm1(np.clip(log_pred, -20.0, 30.0)), floor=floor)
    raise ValueError(f"Unsupported blend scale: {scale}")


def fit_simplex_weights(
    matrix: np.ndarray,
    actual: np.ndarray,
    objective: str = "rmsle",
    scale: str = "log",
    n_restarts: int = 8,
    seed: int = 42,
    floor: float = 1.0,
) -> np.ndarray:
    """Fit nonnegative convex weights summing to 1 via multi-start SLSQP."""
    X = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(actual, dtype=np.float64)
    m = X.shape[1]
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    log_X = np.log1p(np.maximum(X, 0.0))
    log_y = np.log1p(np.maximum(y, 0.0))
    y_var = float(np.maximum(np.var(y), 1.0))

    def loss_fn(w: np.ndarray) -> float:
        if scale == "log":
            pred_log = log_X @ w
            if objective == "rmsle":
                return float(np.mean((pred_log - log_y) ** 2))
            pred = np.expm1(np.clip(pred_log, -20.0, 25.0))
            return float(np.mean((pred - y) ** 2) / y_var)
        pred = np.maximum(X @ w, floor)
        if objective == "rmsle":
            return float(np.mean((np.log1p(pred) - log_y) ** 2))
        return float(np.mean((pred - y) ** 2) / y_var)

    bounds = [(0.0, 1.0)] * m
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    rng = np.random.default_rng(seed)

    starts: list[np.ndarray] = [np.full(m, 1.0 / m, dtype=np.float64)]
    single_losses = [loss_fn(np.eye(m, dtype=np.float64)[i]) for i in range(m)]
    best_idx = int(np.argmin(single_losses))
    starts.append(np.eye(m, dtype=np.float64)[best_idx])
    for _ in range(max(0, n_restarts - 2)):
        starts.append(rng.dirichlet(np.ones(m, dtype=np.float64)))

    best_w = starts[0].copy()
    best_val = float("inf")
    for w0 in starts:
        res = minimize(
            loss_fn,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 400, "ftol": 1e-11},
        )
        w = np.clip(np.asarray(res.x if res.x is not None else w0, dtype=np.float64), 0.0, 1.0)
        total = float(w.sum())
        w = (w / total) if total > 0.0 else np.full(m, 1.0 / m, dtype=np.float64)
        val = loss_fn(w)
        if np.isfinite(val) and val < best_val:
            best_val = val
            best_w = w
    return best_w / float(best_w.sum())


def assign_observable_tiers(
    anchor_pred: np.ndarray,
    edges: np.ndarray | None = None,
    n_bins: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin rows purely from observable anchor-model predictions (never true sale prices)."""
    vals = np.asarray(anchor_pred, dtype=np.float64)
    if edges is None:
        qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        interior = np.unique(np.quantile(vals, qs))
        edges = np.concatenate(([-np.inf], interior, [np.inf]))
    idx = np.clip(np.searchsorted(edges[1:-1], vals, side="right"), 0, len(edges) - 2)
    labels = np.array([f"T{int(i) + 1}" for i in idx], dtype=object)
    return labels, edges


@dataclass
class EnsembleSpec:
    """Serializable Phase 08 ensemble definition referencing verified Phase 07 candidates."""

    name: str
    family: str
    scale: str
    constituents: tuple[str, ...]
    kind: str  # "weighted", "median", "stacker", "moe"
    weights: tuple[float, ...] = ()
    estimator: Any = None
    gate_feature: str = ""
    anchor_model: str = "gbm"
    tier_edges: tuple[float, ...] = ()
    regime_weights: dict[str, tuple[float, ...]] = field(default_factory=dict)
    pred_floor: float = 1.0
    pred_ceiling: float | None = None
    model_paths: dict[str, str] = field(default_factory=dict)
    model_sha256s: dict[str, str] = field(default_factory=dict)

    def predict_from_base(
        self,
        base_frame: pd.DataFrame,
        observable_meta: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Compute USD predictions directly from aligned base-model prediction columns."""
        missing = [m for m in self.constituents if m not in base_frame.columns]
        if missing:
            raise KeyError(f"Missing constituent model columns for {self.name}: {missing}")
        X = base_frame.loc[:, list(self.constituents)].to_numpy(dtype=np.float64)

        if self.kind == "weighted":
            preds = blend_predictions(X, np.asarray(self.weights, dtype=np.float64), scale=self.scale, floor=self.pred_floor)
            return _clip_positive(preds, floor=self.pred_floor, ceiling=self.pred_ceiling)

        if self.kind == "median":
            preds = np.median(X, axis=1)
            return _clip_positive(preds, floor=self.pred_floor, ceiling=self.pred_ceiling)

        if self.kind == "stacker":
            if self.scale == "log":
                feats = np.log1p(np.maximum(X, 0.0))
                raw_out = self.estimator.predict(feats)
                preds = np.expm1(np.clip(raw_out, -20.0, 25.0))
            elif self.scale == "dollar_millions":
                preds = self.estimator.predict(X / 1_000_000.0) * 1_000_000.0
            else:
                preds = self.estimator.predict(X)
            return _clip_positive(preds, floor=self.pred_floor, ceiling=self.pred_ceiling)

        if self.kind == "moe":
            if self.gate_feature == "predicted_tier":
                if self.anchor_model not in base_frame.columns:
                    raise KeyError(f"Anchor model {self.anchor_model} missing for MoE {self.name}")
                anchor_vals = base_frame[self.anchor_model].to_numpy(dtype=np.float64)
                regimes, _ = assign_observable_tiers(anchor_vals, edges=np.asarray(self.tier_edges, dtype=np.float64))
            else:
                if observable_meta is None or self.gate_feature not in observable_meta.columns:
                    raise KeyError(f"Observable gate feature {self.gate_feature} missing for MoE {self.name}")
                regimes = observable_meta[self.gate_feature].astype(str).to_numpy()
            out = np.empty(X.shape[0], dtype=np.float64)
            default_w = np.asarray(self.weights, dtype=np.float64)
            reg_series = pd.Series(regimes)
            for regime_val, pos in reg_series.groupby(reg_series).groups.items():
                idx = np.asarray(pos, dtype=np.int64)
                w = np.asarray(self.regime_weights.get(str(regime_val), default_w), dtype=np.float64)
                out[idx] = blend_predictions(X[idx], w, scale=self.scale, floor=self.pred_floor)
            return _clip_positive(out, floor=self.pred_floor, ceiling=self.pred_ceiling)

        raise ValueError(f"Unknown ensemble kind: {self.kind}")

    def predict_raw(self, raw_X: pd.DataFrame) -> np.ndarray:
        """Load verified Phase 07 candidate pipelines end-to-end and predict on raw dev features."""
        base_cols: dict[str, np.ndarray] = {}
        needed = sorted(set(self.constituents) | ({self.anchor_model} if self.kind == "moe" else set()))
        for name in needed:
            rel = self.model_paths[name]
            path = Path(rel) if Path(rel).is_absolute() else (ROOT / rel)
            expected_sha = self.model_sha256s[name]
            actual_sha = digest(path)
            if actual_sha != expected_sha:
                raise RuntimeError(f"Candidate SHA mismatch for {name}: {actual_sha} != {expected_sha}")
            candidate: ValuationCandidate = joblib.load(path)
            base_cols[name] = candidate.predict(raw_X)
        base_frame = pd.DataFrame(base_cols, index=raw_X.index)
        meta = raw_X.loc[:, [self.gate_feature]].copy() if self.kind == "moe" and self.gate_feature in raw_X.columns else None
        return self.predict_from_base(base_frame, observable_meta=meta)


@dataclass
class BenchmarkMatrices:
    """Verified, aligned OOF and independent 2022 base prediction matrices and baselines."""

    models: tuple[str, ...]
    oof_preds: pd.DataFrame
    oof_meta: pd.DataFrame
    oof_actual: np.ndarray
    v22_preds: pd.DataFrame
    v22_meta: pd.DataFrame
    v22_actual: np.ndarray
    oof_baselines: pd.DataFrame
    v22_baselines: pd.DataFrame
    registry: dict[str, Any]


def _pivot_partition(path: Path, models: tuple[str, ...], expected_sha: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    actual_sha = digest(path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"Prediction parquet hash mismatch for {path}: {actual_sha} != {expected_sha}")
    df = pd.read_parquet(path)
    if df.empty or df["predicted"].isna().any() or (df["predicted"] <= 0).any():
        raise ValueError(f"Invalid predictions found in {path}")
    dups = df.duplicated(subset=["transaction_id", "model"])
    if dups.any():
        raise ValueError(f"Duplicate (transaction_id, model) keys found in {path}")

    df["fold_str"] = df["fold"].astype(str)
    piv = df.pivot(index="transaction_id", columns="model", values="predicted")
    missing_cols = [m for m in models if m not in piv.columns]
    if missing_cols or piv.isna().any().any():
        raise ValueError(f"Incomplete base model matrix in {path}: missing={missing_cols}")

    meta_cols = ["transaction_id", "sale_date", "property_hash", "price_segment", "borough_name", "property_type", "fold_str", "actual"]
    ref = df[df["model"] == models[0]][meta_cols].drop_duplicates("transaction_id").set_index("transaction_id")
    for m in models[1:]:
        other = df[df["model"] == m][["transaction_id", "actual", "fold_str"]].drop_duplicates("transaction_id").set_index("transaction_id")
        if not other.index.equals(ref.index):
            raise ValueError(f"Index mismatch between {models[0]} and {m} in {path}")
        if not np.allclose(other["actual"].to_numpy(), ref["actual"].to_numpy(), rtol=0.0, atol=1e-6):
            raise ValueError(f"Ground truth mismatch between {models[0]} and {m} in {path}")

    ref = ref.sort_values(["fold_str", "sale_date", "transaction_id"], kind="mergesort")
    piv = piv.loc[ref.index, list(models)].copy()
    actual = ref["actual"].to_numpy(dtype=np.float64)
    meta = ref.drop(columns=["actual"]).copy()
    meta["fold"] = meta["fold_str"]
    return piv, meta, actual


def _load_phase06_baselines(cfg: dict[str, Any], oof_meta: pd.DataFrame, v22_meta: pd.DataFrame, oof_actual: np.ndarray, v22_actual: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    p6_active = json.loads((ROOT / cfg["phase06_active_run"]).read_text(encoding="utf-8"))
    run_id = p6_active["run_id"]
    p6_dir = (ROOT / cfg["phase06_active_run"]).parent
    oof_frames = [pd.read_parquet(p6_dir / f"{run_id}_oof_{k}.parquet") for k in range(1, 6)]
    oof_p6 = pd.concat(oof_frames, ignore_index=True)
    v22_p6 = pd.read_parquet(p6_dir / f"{run_id}_independent_2022_2022.parquet")

    base_names = ["comparables", "local_median"]
    oof_b = oof_p6[oof_p6["model"].isin(base_names)].pivot(index="transaction_id", columns="model", values="predicted").loc[oof_meta.index, base_names]
    v22_b = v22_p6[v22_p6["model"].isin(base_names)].pivot(index="transaction_id", columns="model", values="predicted").loc[v22_meta.index, base_names]

    ref_oof = oof_p6[oof_p6["model"] == "comparables"].set_index("transaction_id").loc[oof_meta.index, "actual"].to_numpy(dtype=np.float64)
    ref_v22 = v22_p6[v22_p6["model"] == "comparables"].set_index("transaction_id").loc[v22_meta.index, "actual"].to_numpy(dtype=np.float64)
    if not np.allclose(ref_oof, oof_actual, atol=1e-6) or not np.allclose(ref_v22, v22_actual, atol=1e-6):
        raise ValueError("Phase 06 vs Phase 07 target alignment mismatch")
    return oof_b, v22_b


def load_benchmark_matrices(cfg: dict[str, Any] | None = None) -> BenchmarkMatrices:
    """Load hash-verified Phase 07 dev OOF & 2022 matrices plus Phase 06 reference baselines."""
    cfg = cfg or load_config()
    registry = json.loads((ROOT / cfg["phase07_registry"]).read_text(encoding="utf-8"))
    if registry.get("protected_targets_opened", True):
        raise RuntimeError("Phase 07 registry indicates protected targets were opened")
    models = tuple(cfg["models"])
    oof_preds, oof_meta, oof_actual = _pivot_partition(ROOT / cfg["phase07_oof_parquet"], models, registry["prediction_sha256"]["oof"])
    v22_preds, v22_meta, v22_actual = _pivot_partition(ROOT / cfg["phase07_2022_parquet"], models, registry["prediction_sha256"]["independent_2022"])
    oof_baselines, v22_baselines = _load_phase06_baselines(cfg, oof_meta, v22_meta, oof_actual, v22_actual)
    return BenchmarkMatrices(
        models=models,
        oof_preds=oof_preds,
        oof_meta=oof_meta,
        oof_actual=oof_actual,
        v22_preds=v22_preds,
        v22_meta=v22_meta,
        v22_actual=v22_actual,
        oof_baselines=oof_baselines,
        v22_baselines=v22_baselines,
        registry=registry,
    )


def enumerate_equal_subsets(
    oof_preds: pd.DataFrame,
    oof_actual: np.ndarray,
    v22_preds: pd.DataFrame,
    v22_actual: np.ndarray,
    models: tuple[str, ...],
) -> pd.DataFrame:
    """Evaluate all 2^M - 1 = 511 nonempty equal-weight subsets in dollar and log1p scales."""
    P_oof = oof_preds.loc[:, list(models)].to_numpy(dtype=np.float64)
    P_v22 = v22_preds.loc[:, list(models)].to_numpy(dtype=np.float64)
    log_oof = np.log1p(P_oof)
    log_v22 = np.log1p(P_v22)
    log_y_oof = np.log1p(oof_actual)
    log_y_v22 = np.log1p(v22_actual)

    rows: list[dict[str, Any]] = []
    m_len = len(models)
    for bitmask in range(1, 1 << m_len):
        cols = [j for j in range(m_len) if (bitmask >> j) & 1]
        k = len(cols)
        label = "+".join(models[j] for j in cols)

        # Arithmetic dollar average
        d_oof = P_oof[:, cols].mean(axis=1)
        d_v22 = P_v22[:, cols].mean(axis=1)
        # Geometric / log1p average
        l_oof = np.expm1(log_oof[:, cols].mean(axis=1))
        l_v22 = np.expm1(log_v22[:, cols].mean(axis=1))

        for scale, p_o, p_v in (("dollar", d_oof, d_v22), ("log", l_oof, l_v22)):
            err_o = p_o - oof_actual
            err_v = p_v - v22_actual
            lerr_o = np.log1p(np.maximum(p_o, 0.0)) - log_y_oof
            lerr_v = np.log1p(np.maximum(p_v, 0.0)) - log_y_v22
            rows.append(
                {
                    "subset_id": int(bitmask),
                    "scale": scale,
                    "size": k,
                    "models": label,
                    "oof_rmsle": float(np.sqrt(np.mean(lerr_o * lerr_o))),
                    "oof_rmse": float(np.sqrt(np.mean(err_o * err_o))),
                    "oof_mae": float(np.mean(np.abs(err_o))),
                    "v22_rmsle": float(np.sqrt(np.mean(lerr_v * lerr_v))),
                    "v22_rmse": float(np.sqrt(np.mean(err_v * err_v))),
                    "v22_mae": float(np.mean(np.abs(err_v))),
                }
            )
    return pd.DataFrame(rows).sort_values(["scale", "oof_rmsle", "size", "models"]).reset_index(drop=True)


def fit_candidate_spec(
    rule: dict[str, Any],
    train_preds: pd.DataFrame,
    train_meta: pd.DataFrame,
    train_actual: np.ndarray,
    cfg: dict[str, Any],
    model_paths: dict[str, str],
    model_sha256s: dict[str, str],
) -> EnsembleSpec:
    """Fit any named Phase 08 ensemble strategy purely on training OOF rows."""
    name = str(rule["name"])
    family = str(rule["family"])
    scale = str(rule["scale"])
    kind = str(rule["kind"])
    floor = float(cfg["prediction_floor_usd"])
    train_max = float(np.max(train_actual))
    seed = int(cfg["seed"])

    # Determine constituents dynamically if rule selects from training OOF ranking
    if "select_rule" in rule:
        all_models = tuple(cfg["models"])
        log_y = np.log1p(train_actual)
        scores = {m: float(np.sqrt(np.mean((np.log1p(train_preds[m].to_numpy()) - log_y) ** 2))) for m in all_models}
        ranked = [m for m, _ in sorted(scores.items(), key=lambda kv: kv[1])]
        sr = rule["select_rule"]
        if sr.startswith("top_"):
            k = int(sr.split("_")[1])
            constituents = tuple(ranked[:k])
        elif sr.startswith("best_subset_k") or sr == "best_subset_any":
            k_target = None if sr == "best_subset_any" else int(sr.replace("best_subset_k", ""))
            P_tr = train_preds.loc[:, list(all_models)].to_numpy(dtype=np.float64)
            log_P = np.log1p(P_tr)
            best_score = float("inf")
            best_cols: list[int] = [0]
            for bitmask in range(1, 1 << len(all_models)):
                cols = [j for j in range(len(all_models)) if (bitmask >> j) & 1]
                if k_target is not None and len(cols) != k_target:
                    continue
                pred = P_tr[:, cols].mean(axis=1) if scale == "dollar" else np.expm1(log_P[:, cols].mean(axis=1))
                rmsle = float(np.sqrt(np.mean((np.log1p(np.maximum(pred, 0.0)) - log_y) ** 2)))
                if rmsle < best_score:
                    best_score = rmsle
                    best_cols = cols
            constituents = tuple(all_models[j] for j in best_cols)
        else:
            raise ValueError(f"Unknown select_rule: {sr}")
    else:
        constituents = tuple(rule["constituents"])

    X = train_preds.loc[:, list(constituents)].to_numpy(dtype=np.float64)
    k = len(constituents)

    if kind == "weighted":
        if rule.get("fit_mode") == "equal":
            w = np.full(k, 1.0 / k, dtype=np.float64)
        else:
            w = fit_simplex_weights(
                X,
                train_actual,
                objective=str(rule.get("objective", "rmsle")),
                scale=scale,
                n_restarts=int(cfg["simplex_restarts"]),
                seed=seed,
                floor=floor,
            )
        return EnsembleSpec(
            name=name,
            family=family,
            scale=scale,
            constituents=constituents,
            kind="weighted",
            weights=tuple(float(v) for v in w),
            pred_floor=floor,
            pred_ceiling=train_max,
            model_paths=model_paths,
            model_sha256s=model_sha256s,
        )

    if kind == "median":
        return EnsembleSpec(
            name=name,
            family=family,
            scale="dollar",
            constituents=constituents,
            kind="median",
            pred_floor=floor,
            pred_ceiling=train_max,
            model_paths=model_paths,
            model_sha256s=model_sha256s,
        )

    if kind == "stacker":
        stack_type = str(rule["stack_type"])
        alphas = tuple(float(a) for a in cfg["ridge_alphas"])
        if scale == "log":
            feats = np.log1p(np.maximum(X, 0.0))
            target = np.log1p(np.maximum(train_actual, 0.0))
        elif scale == "dollar_millions":
            feats = X / 1_000_000.0
            target = train_actual / 1_000_000.0
        else:
            feats = X
            target = train_actual

        if stack_type == "ridge_cv":
            est = RidgeCV(alphas=alphas, fit_intercept=bool(rule.get("fit_intercept", True))).fit(feats, target)
        elif stack_type == "positive_ridge":
            est = Ridge(alpha=float(rule.get("alpha", 1.0)), positive=True, fit_intercept=bool(rule.get("fit_intercept", False))).fit(feats, target)
        elif stack_type == "huber":
            est = HuberRegressor(alpha=float(rule.get("alpha", 10.0)), max_iter=500, epsilon=1.35).fit(feats, target)
        elif stack_type == "hgbr":
            est = HistGradientBoostingRegressor(
                loss="squared_error",
                max_depth=2,
                max_iter=40,
                learning_rate=0.06,
                min_samples_leaf=150,
                l2_regularization=25.0,
                random_state=seed,
            ).fit(feats, target)
        else:
            raise ValueError(f"Unknown stack_type: {stack_type}")

        return EnsembleSpec(
            name=name,
            family=family,
            scale=scale,
            constituents=constituents,
            kind="stacker",
            estimator=est,
            pred_floor=floor,
            pred_ceiling=train_max,
            model_paths=model_paths,
            model_sha256s=model_sha256s,
        )

    if kind == "moe":
        gate_feature = str(rule["gate_feature"])
        anchor_model = str(rule.get("anchor_model", "gbm"))
        shrink = float(cfg["moe_shrinkage_to_global"])
        global_w = fit_simplex_weights(
            X,
            train_actual,
            objective="rmsle",
            scale=scale,
            n_restarts=int(cfg["simplex_restarts"]),
            seed=seed,
            floor=floor,
        )
        edges: tuple[float, ...] = ()
        if gate_feature == "predicted_tier":
            regimes, edge_arr = assign_observable_tiers(train_preds[anchor_model].to_numpy(dtype=np.float64), n_bins=4)
            edges = tuple(float(e) for e in edge_arr)
        else:
            regimes = train_meta[gate_feature].astype(str).to_numpy()

        regime_weights: dict[str, tuple[float, ...]] = {}
        reg_series = pd.Series(regimes)
        for regime_val, pos in reg_series.groupby(reg_series).groups.items():
            idx = np.asarray(pos, dtype=np.int64)
            if len(idx) < 50:
                regime_weights[str(regime_val)] = tuple(float(v) for v in global_w)
                continue
            local_w = fit_simplex_weights(
                X[idx],
                train_actual[idx],
                objective="rmsle",
                scale=scale,
                n_restarts=max(4, int(cfg["simplex_restarts"]) // 2),
                seed=seed,
                floor=floor,
            )
            blended = (1.0 - shrink) * local_w + shrink * global_w
            blended = blended / float(blended.sum())
            regime_weights[str(regime_val)] = tuple(float(v) for v in blended)

        return EnsembleSpec(
            name=name,
            family=family,
            scale=scale,
            constituents=constituents,
            kind="moe",
            weights=tuple(float(v) for v in global_w),
            gate_feature=gate_feature,
            anchor_model=anchor_model,
            tier_edges=edges,
            regime_weights=regime_weights,
            pred_floor=floor,
            pred_ceiling=train_max,
            model_paths=model_paths,
            model_sha256s=model_sha256s,
        )

    raise ValueError(f"Unknown ensemble kind: {kind}")


def build_candidate_rules(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build finite evaluated candidate list covering singles, pairs, top-k, subsets, convex, stackers, and MoEs."""
    models = tuple(cfg["models"])
    boost_only = ("gbm", "xgboost", "lightgbm", "catboost")
    top5 = ("gbm", "xgboost", "lightgbm", "forest", "catboost")
    rules: list[dict[str, Any]] = []

    for m in models:
        rules.append({"name": f"single_{m}", "family": "single", "scale": "dollar", "kind": "weighted", "fit_mode": "equal", "constituents": (m,)})

    for a, b in cfg["named_pairs"]:
        for scale in ("dollar", "log"):
            rules.append({"name": f"pair_{a}_{b}_{scale}", "family": "diverse_pair", "scale": scale, "kind": "weighted", "fit_mode": "equal", "constituents": (a, b)})

    for k in range(2, 10):
        for scale in ("dollar", "log"):
            rules.append({"name": f"equal_top{k}_{scale}", "family": "equal_topk", "scale": scale, "kind": "weighted", "fit_mode": "equal", "select_rule": f"top_{k}"})

    rules.append({"name": "all9_median", "family": "robust_aggregate", "scale": "dollar", "kind": "median", "constituents": models})
    rules.append({"name": "equal_boost4_log", "family": "boosting_equal", "scale": "log", "kind": "weighted", "fit_mode": "equal", "constituents": boost_only})
    rules.append({"name": "equal_top5_tree_log", "family": "tree_equal", "scale": "log", "kind": "weighted", "fit_mode": "equal", "constituents": top5})

    for sr, tag in (("best_subset_k2", "best_pair"), ("best_subset_k3", "best_triple"), ("best_subset_k4", "best_quad"), ("best_subset_any", "best_subset")):
        for scale in ("dollar", "log"):
            rules.append({"name": f"{tag}_oof_{scale}", "family": "subset_search", "scale": scale, "kind": "weighted", "fit_mode": "equal", "select_rule": sr})

    # Constrained simplex blends
    for name, constituents, scale, obj in (
        ("simplex_rmsle_log_all9", models, "log", "rmsle"),
        ("simplex_rmsle_log_top5", top5, "log", "rmsle"),
        ("simplex_rmsle_log_boost4", boost_only, "log", "rmsle"),
        ("simplex_rmsle_dollar_all9", models, "dollar", "rmsle"),
        ("simplex_rmsle_dollar_top5", top5, "dollar", "rmsle"),
        ("simplex_rmse_dollar_all9", models, "dollar", "rmse"),
        ("simplex_rmse_dollar_top5", top5, "dollar", "rmse"),
    ):
        rules.append({"name": name, "family": "convex_simplex", "scale": scale, "kind": "weighted", "fit_mode": "simplex", "objective": obj, "constituents": constituents})

    # Regularized & nonlinear stacking meta-models
    rules.extend([
        {"name": "nnls_dollar_all9", "family": "stacking_linear", "scale": "dollar", "kind": "stacker", "stack_type": "positive_ridge", "alpha": 1.0, "fit_intercept": False, "constituents": models},
        {"name": "ridge_log_stack_all9", "family": "stacking_linear", "scale": "log", "kind": "stacker", "stack_type": "ridge_cv", "fit_intercept": True, "constituents": models},
        {"name": "ridge_log_stack_no_intercept_all9", "family": "stacking_linear", "scale": "log", "kind": "stacker", "stack_type": "ridge_cv", "fit_intercept": False, "constituents": models},
        {"name": "ridge_log_stack_top5", "family": "stacking_linear", "scale": "log", "kind": "stacker", "stack_type": "ridge_cv", "fit_intercept": True, "constituents": top5},
        {"name": "ridge_log_stack_boost4", "family": "stacking_linear", "scale": "log", "kind": "stacker", "stack_type": "ridge_cv", "fit_intercept": True, "constituents": boost_only},
        {"name": "ridge_dollar_stack_all9", "family": "stacking_linear", "scale": "dollar_millions", "kind": "stacker", "stack_type": "ridge_cv", "fit_intercept": True, "constituents": models},
        {"name": "huber_log_stack_all9", "family": "stacking_robust", "scale": "log", "kind": "stacker", "stack_type": "huber", "alpha": 10.0, "constituents": models},
        {"name": "huber_log_stack_top5", "family": "stacking_robust", "scale": "log", "kind": "stacker", "stack_type": "huber", "alpha": 10.0, "constituents": top5},
        {"name": "huber_log_stack_boost4", "family": "stacking_robust", "scale": "log", "kind": "stacker", "stack_type": "huber", "alpha": 10.0, "constituents": boost_only},
        {"name": "hgbr_log_stack_all9", "family": "stacking_nonlinear", "scale": "log", "kind": "stacker", "stack_type": "hgbr", "constituents": models},
        {"name": "hgbr_log_stack_top5", "family": "stacking_nonlinear", "scale": "log", "kind": "stacker", "stack_type": "hgbr", "constituents": top5},
    ])

    # Observable-only Mixture of Experts (never true sale_price / price_segment)
    for gate in ("predicted_tier", "borough_name", "property_type"):
        rules.append({"name": f"moe_{gate}_top5_log", "family": "moe_observable", "scale": "log", "kind": "moe", "gate_feature": gate, "anchor_model": "gbm", "constituents": top5})
        rules.append({"name": f"moe_{gate}_all9_log", "family": "moe_observable", "scale": "log", "kind": "moe", "gate_feature": gate, "anchor_model": "gbm", "constituents": models})
    return rules


def _weight_records(spec: EnsembleSpec, stage: str, fold_label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if spec.kind == "weighted":
        for m, w in zip(spec.constituents, spec.weights):
            rows.append({"candidate": spec.name, "stage": stage, "fold": fold_label, "regime": "global", "scale": spec.scale, "model": m, "weight": float(w), "intercept": 0.0})
    elif spec.kind == "stacker" and hasattr(spec.estimator, "coef_"):
        intercept = float(getattr(spec.estimator, "intercept_", 0.0))
        for m, c in zip(spec.constituents, np.asarray(spec.estimator.coef_, dtype=np.float64)):
            rows.append({"candidate": spec.name, "stage": stage, "fold": fold_label, "regime": "global", "scale": spec.scale, "model": m, "weight": float(c), "intercept": intercept})
    elif spec.kind == "moe":
        for regime, vec in spec.regime_weights.items():
            for m, w in zip(spec.constituents, vec):
                rows.append({"candidate": spec.name, "stage": stage, "fold": fold_label, "regime": str(regime), "scale": spec.scale, "model": m, "weight": float(w), "intercept": 0.0})
    return rows


def _candidate_cost(constituents: tuple[str, ...], registry: dict[str, Any], meta_fit_s: float) -> dict[str, Any]:
    cand_map = registry["candidate_models"]
    return {
        "constituent_count": len(constituents),
        "constituents": "+".join(constituents),
        "base_fit_seconds_sum": float(sum(cand_map[m]["fit_seconds"] for m in constituents)),
        "base_inference_seconds_sum": float(sum(cand_map[m]["inference_seconds"] for m in constituents)),
        "base_artifact_bytes_sum": int(sum(cand_map[m]["size_bytes"] for m in constituents)),
        "meta_fit_seconds": float(meta_fit_s),
    }


def _select_phase08_candidate(summary: pd.DataFrame, near_tie_rmsle: float) -> tuple[str, str]:
    """Select Phase 08 champion objectively without claiming global optimality."""
    gbm_row = summary.loc[summary["candidate"] == "single_gbm"].iloc[0]
    gbm_nested = float(gbm_row["nested_oof_rmsle"])
    gbm_v22 = float(gbm_row["v22_rmsle"])

    # Rank non-single, non-baseline ensembles by independent 2022 + nested OOF consistency
    pool = summary[~summary["family"].isin({"single", "phase06_baseline"})].copy()
    pool["delta_vs_gbm_nested"] = pool["nested_oof_rmsle"] - gbm_nested
    pool["delta_vs_gbm_v22"] = pool["v22_rmsle"] - gbm_v22
    pool["mean_oof_v22_rmsle"] = 0.5 * (pool["nested_oof_rmsle"] + pool["v22_rmsle"])
    pool = pool.sort_values(["v22_rmsle", "nested_oof_rmsle", "base_artifact_bytes_sum"])

    best = pool.iloc[0]
    best_name = str(best["candidate"])
    # Check if a much lighter ensemble is within near_tie_rmsle on 2022 AND nested OOF
    within_tie = pool[
        (pool["v22_rmsle"] <= float(best["v22_rmsle"]) + near_tie_rmsle)
        & (pool["nested_oof_rmsle"] <= float(best["nested_oof_rmsle"]) + near_tie_rmsle)
        & (pool["base_artifact_bytes_sum"] < float(best["base_artifact_bytes_sum"]) * 0.25)
    ].sort_values(["base_artifact_bytes_sum", "v22_rmsle"])

    if float(best["delta_vs_gbm_v22"]) >= 0.0 and float(best["delta_vs_gbm_nested"]) >= 0.0:
        return "single_gbm", "No ensemble improved on single_gbm across nested OOF and independent 2022; retain single_gbm."

    if not within_tie.empty:
        lite = within_tie.iloc[0]
        lite_name = str(lite["candidate"])
        reason = (
            f"{lite_name} matches {best_name} within near_tie_rmsle={near_tie_rmsle:.3f} on both nested OOF "
            f"({float(lite['nested_oof_rmsle']):.6f} vs {float(best['nested_oof_rmsle']):.6f}) and 2022 "
            f"({float(lite['v22_rmsle']):.6f} vs {float(best['v22_rmsle']):.6f}) while avoiding the 8.44 MB RandomForest artifact "
            f"({int(lite['base_artifact_bytes_sum']):,} B vs {int(best['base_artifact_bytes_sum']):,} B) and outperforms single_gbm."
        )
        return lite_name, reason

    reason = (
        f"{best_name} achieves the lowest independent 2022 RMSLE ({float(best['v22_rmsle']):.6f} vs single_gbm {gbm_v22:.6f}) "
        f"with consistent nested OOF performance ({float(best['nested_oof_rmsle']):.6f} vs {gbm_nested:.6f})."
    )
    return best_name, reason


def dry_run() -> None:
    """Validate frozen Phase 08 inputs cleanly without touching calibration or final labels."""
    cfg = load_config()
    mats = load_benchmark_matrices(cfg)
    rules = build_candidate_rules(cfg)
    print(
        json.dumps(
            {
                "phase": "08",
                "status": "DRY_RUN_OK",
                "oof_rows": int(len(mats.oof_actual)),
                "v22_rows": int(len(mats.v22_actual)),
                "base_models": list(mats.models),
                "candidate_rules": len(rules),
                "protected_targets_opened": False,
            },
            indent=2,
        )
    )


def verify_end_to_end_selected(spec: EnsembleSpec, v22_preds: pd.DataFrame) -> dict[str, Any]:
    """Load Phase 07 candidate artifacts once on frozen 2022 features to measure real latency & exact parity."""
    X_dev, _, _, _, _ = development()
    v22_ids = v22_preds.index
    X_v22 = X_dev.loc[v22_ids]
    t0 = time.perf_counter()
    raw_pred = spec.predict_raw(X_v22)
    elapsed = time.perf_counter() - t0
    cached_pred = spec.predict_from_base(v22_preds, observable_meta=X_v22)
    max_diff = float(np.max(np.abs(raw_pred - cached_pred)))
    if not np.allclose(raw_pred, cached_pred, rtol=1e-6, atol=1e-5):
        raise RuntimeError(f"End-to-end raw inference parity failed for {spec.name}: max_diff={max_diff}")
    return {
        "candidate": spec.name,
        "v22_rows": int(len(v22_ids)),
        "end_to_end_v22_seconds": float(elapsed),
        "max_abs_diff_vs_cached_usd": max_diff,
        "peak_working_set_bytes": int(peak_working_set_bytes()),
    }


def run_ensemble_study(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute full Phase 08 ensemble study, persist caches/artifacts, and invoke diagnostics."""
    from src.phase08_diagnostics import generate_diagnostics

    t_start = time.perf_counter()
    cfg = cfg or load_config()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    PHASE08_DIR.mkdir(parents=True, exist_ok=True)

    mats = load_benchmark_matrices(cfg)
    model_paths = {m: mats.registry["candidate_models"][m]["path"] for m in mats.models}
    model_sha256s = {m: mats.registry["candidate_models"][m]["sha256"] for m in mats.models}

    # 1. Exhaustive 511 nonempty equal-weight subset sweep (dollar & log1p scales)
    subsets_df = enumerate_equal_subsets(mats.oof_preds, mats.oof_actual, mats.v22_preds, mats.v22_actual, mats.models)
    subsets_df.to_csv(PHASE08_DIR / "subset_search_511.csv", index=False)

    # 2. Structured ensemble benchmark across nested OOF (folds 2..5) + full OOF -> independent 2022
    rules = build_candidate_rules(cfg)
    nested_folds = tuple(str(f) for f in cfg["nested_oof_eval_folds"])
    oof_fold_series = mats.oof_meta["fold"].astype(str)
    nested_mask = oof_fold_series.isin(nested_folds).to_numpy()
    nested_idx = mats.oof_meta.index[nested_mask]

    summary_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    nested_long: list[pd.DataFrame] = []
    v22_long: list[pd.DataFrame] = []
    full_specs: dict[str, EnsembleSpec] = {}
    nested_pred_map: dict[str, np.ndarray] = {}
    v22_pred_map: dict[str, np.ndarray] = {}

    for rule in rules:
        cname = str(rule["name"])
        # Nested chronological evaluation: fit on folds < k, score fold k (k in 2,3,4,5)
        nested_pred_series = pd.Series(index=nested_idx, dtype=np.float64)
        nested_fit_seconds = 0.0
        for fold_k in nested_folds:
            tr_mask = (oof_fold_series.astype(int) < int(fold_k)).to_numpy()
            va_mask = (oof_fold_series == fold_k).to_numpy()
            tf0 = time.perf_counter()
            fold_spec = fit_candidate_spec(
                rule,
                mats.oof_preds.iloc[tr_mask],
                mats.oof_meta.iloc[tr_mask],
                mats.oof_actual[tr_mask],
                cfg,
                model_paths,
                model_sha256s,
            )
            nested_fit_seconds += time.perf_counter() - tf0
            nested_pred_series.loc[mats.oof_meta.index[va_mask]] = fold_spec.predict_from_base(
                mats.oof_preds.iloc[va_mask], observable_meta=mats.oof_meta.iloc[va_mask]
            )
            weight_rows.extend(_weight_records(fold_spec, "nested_oof", fold_k))

        # Full-OOF fit (folds 1..5 -> independent_2022)
        tf1 = time.perf_counter()
        full_spec = fit_candidate_spec(rule, mats.oof_preds, mats.oof_meta, mats.oof_actual, cfg, model_paths, model_sha256s)
        full_fit_s = time.perf_counter() - tf1
        full_specs[cname] = full_spec
        weight_rows.extend(_weight_records(full_spec, "full_oof", "1_5"))

        oof_ref_pred = full_spec.predict_from_base(mats.oof_preds, observable_meta=mats.oof_meta)
        v22_pred = full_spec.predict_from_base(mats.v22_preds, observable_meta=mats.v22_meta)
        nested_arr = nested_pred_series.to_numpy(dtype=np.float64)

        m_nested = valuation_metrics(mats.oof_actual[nested_mask], nested_arr)
        m_oof_ref = valuation_metrics(mats.oof_actual, oof_ref_pred)
        m_v22 = valuation_metrics(mats.v22_actual, v22_pred)
        cost = _candidate_cost(full_spec.constituents, mats.registry, nested_fit_seconds + full_fit_s)

        summary_rows.append(
            {
                "candidate": cname,
                "family": str(rule["family"]),
                "scale": full_spec.scale,
                "constituent_count": cost["constituent_count"],
                "constituents": cost["constituents"],
                "base_fit_seconds_sum": cost["base_fit_seconds_sum"],
                "base_inference_seconds_sum": cost["base_inference_seconds_sum"],
                "base_artifact_bytes_sum": cost["base_artifact_bytes_sum"],
                "meta_fit_seconds": cost["meta_fit_seconds"],
                "nested_oof_rows": m_nested["rows"],
                "nested_oof_rmsle": m_nested["rmsle"],
                "nested_oof_rmse": m_nested["rmse"],
                "nested_oof_mae": m_nested["mae"],
                "nested_oof_mdape_pct": m_nested["mdape_pct"],
                "nested_oof_r2": m_nested["r2"],
                "oof_in_meta_rmsle": m_oof_ref["rmsle"],
                "v22_rows": m_v22["rows"],
                "v22_rmsle": m_v22["rmsle"],
                "v22_rmse": m_v22["rmse"],
                "v22_mae": m_v22["mae"],
                "v22_mdape_pct": m_v22["mdape_pct"],
                "v22_r2": m_v22["r2"],
                "v22_bias": m_v22["bias"],
                "v22_underprediction_rate": m_v22["underprediction_rate"],
            }
        )

        nested_pred_map[cname] = nested_arr
        v22_pred_map[cname] = v22_pred

        nested_long.append(
            pd.DataFrame(
                {
                    "transaction_id": nested_idx,
                    "partition": "nested_oof",
                    "model": cname,
                    "actual": mats.oof_actual[nested_mask],
                    "predicted": nested_arr,
                    "sale_date": mats.oof_meta.loc[nested_idx, "sale_date"].to_numpy(),
                    "price_segment": mats.oof_meta.loc[nested_idx, "price_segment"].to_numpy(),
                    "borough_name": mats.oof_meta.loc[nested_idx, "borough_name"].to_numpy(),
                }
            )
        )
        v22_long.append(
            pd.DataFrame(
                {
                    "transaction_id": mats.v22_meta.index,
                    "partition": "independent_2022",
                    "model": cname,
                    "actual": mats.v22_actual,
                    "predicted": v22_pred,
                    "sale_date": mats.v22_meta["sale_date"].to_numpy(),
                    "price_segment": mats.v22_meta["price_segment"].to_numpy(),
                    "borough_name": mats.v22_meta["borough_name"].to_numpy(),
                }
            )
        )

    # Also include Phase 06 comparables baseline into comparison summary & long prediction tables
    for b_name in ("comparables", "local_median"):
        b_nested = mats.oof_baselines.loc[nested_idx, b_name].to_numpy(dtype=np.float64)
        b_full = mats.oof_baselines[b_name].to_numpy(dtype=np.float64)
        b_v22 = mats.v22_baselines[b_name].to_numpy(dtype=np.float64)
        mn = valuation_metrics(mats.oof_actual[nested_mask], b_nested)
        mf = valuation_metrics(mats.oof_actual, b_full)
        mv = valuation_metrics(mats.v22_actual, b_v22)
        summary_rows.append(
            {
                "candidate": f"baseline_{b_name}",
                "family": "phase06_baseline",
                "scale": "dollar",
                "constituent_count": 0,
                "constituents": b_name,
                "base_fit_seconds_sum": 0.0,
                "base_inference_seconds_sum": 0.0,
                "base_artifact_bytes_sum": 0,
                "meta_fit_seconds": 0.0,
                "nested_oof_rows": mn["rows"],
                "nested_oof_rmsle": mn["rmsle"],
                "nested_oof_rmse": mn["rmse"],
                "nested_oof_mae": mn["mae"],
                "nested_oof_mdape_pct": mn["mdape_pct"],
                "nested_oof_r2": mn["r2"],
                "oof_in_meta_rmsle": mf["rmsle"],
                "v22_rows": mv["rows"],
                "v22_rmsle": mv["rmsle"],
                "v22_rmse": mv["rmse"],
                "v22_mae": mv["mae"],
                "v22_mdape_pct": mv["mdape_pct"],
                "v22_r2": mv["r2"],
                "v22_bias": mv["bias"],
                "v22_underprediction_rate": mv["underprediction_rate"],
            }
        )
        nested_long.append(
            pd.DataFrame(
                {
                    "transaction_id": nested_idx,
                    "partition": "nested_oof",
                    "model": f"baseline_{b_name}",
                    "actual": mats.oof_actual[nested_mask],
                    "predicted": b_nested,
                    "sale_date": mats.oof_meta.loc[nested_idx, "sale_date"].to_numpy(),
                    "price_segment": mats.oof_meta.loc[nested_idx, "price_segment"].to_numpy(),
                    "borough_name": mats.oof_meta.loc[nested_idx, "borough_name"].to_numpy(),
                }
            )
        )
        v22_long.append(
            pd.DataFrame(
                {
                    "transaction_id": mats.v22_meta.index,
                    "partition": "independent_2022",
                    "model": f"baseline_{b_name}",
                    "actual": mats.v22_actual,
                    "predicted": b_v22,
                    "sale_date": mats.v22_meta["sale_date"].to_numpy(),
                    "price_segment": mats.v22_meta["price_segment"].to_numpy(),
                    "borough_name": mats.v22_meta["borough_name"].to_numpy(),
                }
            )
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(["v22_rmsle", "nested_oof_rmsle"]).reset_index(drop=True)
    weights_df = pd.DataFrame(weight_rows)
    summary_df.to_csv(REPORTS_DIR / "ensemble_candidates.csv", index=False)
    weights_df.to_csv(REPORTS_DIR / "ensemble_weights.csv", index=False)

    # Objective selection & persisted lightweight artifact + end-to-end parity check
    selected_name, selection_reason = _select_phase08_candidate(summary_df, float(cfg["near_tie_rmsle"]))
    selected_spec = full_specs[selected_name]
    lowest_v22_name = str(summary_df[summary_df["family"] != "phase06_baseline"].iloc[0]["candidate"])

    selected_path = MODELS_DIR / "selected_ensemble.joblib"
    joblib.dump(selected_spec, selected_path)
    reloaded_spec: EnsembleSpec = joblib.load(selected_path)
    reloaded_v22 = reloaded_spec.predict_from_base(mats.v22_preds, observable_meta=mats.v22_meta)
    if not np.allclose(reloaded_v22, v22_pred_map[selected_name], rtol=0.0, atol=1e-10):
        raise RuntimeError("Selected ensemble joblib round-trip parity failed")

    # Save backup artifact if lowest 2022 differs from parsimonious champion
    lowest_path = MODELS_DIR / "lowest_v22_ensemble.joblib"
    joblib.dump(full_specs[lowest_v22_name], lowest_path)

    e2e_stats = verify_end_to_end_selected(reloaded_spec, mats.v22_preds)

    # Save local Parquet caches for Phase 09 downstream calibration
    nested_df = pd.concat(nested_long, ignore_index=True)
    v22_df = pd.concat(v22_long, ignore_index=True)
    nested_df.to_parquet(DATA_CACHE_DIR / "predictions_oof_nested.parquet", index=False)
    v22_df.to_parquet(DATA_CACHE_DIR / "predictions_2022.parquet", index=False)

    registry_out = {
        "phase": "08",
        "selected_candidate": selected_name,
        "lowest_v22_candidate": lowest_v22_name,
        "selection_reason": selection_reason,
        "near_tie_rmsle": float(cfg["near_tie_rmsle"]),
        "protected_targets_opened": False,
        "artifacts": {
            "selected_ensemble": {
                "path": str(selected_path.relative_to(ROOT)),
                "sha256": digest(selected_path),
                "size_bytes": int(selected_path.stat().st_size),
                "constituents": list(selected_spec.constituents),
                "scale": selected_spec.scale,
                "kind": selected_spec.kind,
                "weights": (
                    [float(c) for c in selected_spec.estimator.coef_]
                    if selected_spec.kind == "stacker" and hasattr(selected_spec.estimator, "coef_")
                    else list(selected_spec.weights)
                ),
                "intercept": (
                    float(getattr(selected_spec.estimator, "intercept_", 0.0))
                    if selected_spec.kind == "stacker"
                    else 0.0
                ),
                "constituent_sha256s": {m: selected_spec.model_sha256s[m] for m in selected_spec.constituents},
            },
            "lowest_v22_ensemble": {
                "path": str(lowest_path.relative_to(ROOT)),
                "sha256": digest(lowest_path),
                "size_bytes": int(lowest_path.stat().st_size),
                "constituents": list(full_specs[lowest_v22_name].constituents),
                "scale": full_specs[lowest_v22_name].scale,
            },
        },
        "end_to_end_verification": e2e_stats,
    }
    (MODELS_DIR / "ensemble_registry.json").write_text(json.dumps(registry_out, indent=2), encoding="utf-8")

    # Run diagnostics, paired bootstrap intervals, plots, report, and verification manifest
    diag = generate_diagnostics(
        cfg=cfg,
        mats=mats,
        summary_df=summary_df,
        subsets_df=subsets_df,
        weights_df=weights_df,
        nested_long=nested_df,
        v22_long=v22_df,
        selected_name=selected_name,
        lowest_v22_name=lowest_v22_name,
        selection_reason=selection_reason,
        e2e_stats=e2e_stats,
        elapsed_seconds=float(time.perf_counter() - t_start),
    )
    return {"selected": selected_name, "lowest_v22": lowest_v22_name, "summary_rows": len(summary_df), **diag}


if __name__ == "__main__":
    print(json.dumps(run_ensemble_study(), indent=2))
