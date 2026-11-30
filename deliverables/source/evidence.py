"""Values, tables and colour figures for the report and slides, read from saved results.

Nothing is refitted. Only the price histogram reads row-level data, and it is limited to 2019-2022.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"
FIG = ROOT / "deliverables/source/figures"
NAMES = {"tree": "Decision Tree", "forest": "Random Forest", "adaboost": "AdaBoost", "gbm": "Gradient Boosting",
         "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost", "ridge": "Ridge",
         "pca_ridge": "PCA + Ridge", "global_mean": "Global mean", "global_median": "Global median",
         "local_median": "Neighbourhood median", "core_ols": "OLS (core features)",
         "comparables": "Comparable sales", "full_ridge": "Ridge (earlier baseline)",
         "locked_ensemble": "Final ensemble", "limited_gbm": "Limited-input GBM",
         "stack_top5": "Five-model stack", "stack_boost4": "Four-booster stack"}
NINE = ["gbm", "xgboost", "lightgbm", "forest", "catboost", "ridge", "pca_ridge", "tree", "adaboost"]
BASE = ["comparables", "local_median", "global_median", "global_mean", "core_ols"]
usd = lambda v: ("-" if v < 0 else "") + f"${abs(v):,.0f}"
k = lambda v: ("-" if v < 0 else "") + f"${abs(v) / 1000:,.0f}k"


def csv(name):
    return pd.read_csv(R / name)


def js(name):
    return json.loads((R / name).read_text(encoding="utf-8-sig"))


def table(head, rows):
    line = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(head), line(["---"] + ["---:"] * (len(head) - 1)), *map(line, rows)])


def values():
    v, t = {}, {}
    # Data
    water = csv("phase03/sequential_waterfall.csv").set_index(["stage", "year"])
    rec = csv("phase04/primary_reconciliation.csv")
    v["raw"] = f"{water.loc['outside_primary_scope', 'previous'].sum():,}"
    v["scope"] = f"{water.loc['outside_primary_scope', 'surviving'].sum():,}"
    v["price_drop"] = f"{water.loc['below_preliminary_price_threshold', 'excluded'].sum():,}"
    v["price_drop24"] = f"{water.loc[('below_preliminary_price_threshold', 2024), 'excluded']:,}"
    v["clean"] = f"{rec['rows'].sum():,}"
    clean = csv("phase03/cleaning_reconciliation.csv")
    kept, total = clean[clean.reason.eq("retained")].set_index("year")["count"], clean.groupby("year")["count"].sum()
    for year in (2019, 2024):
        v[f"keep{year}"] = f"{100 * kept[year] / total[year]:.1f}%"
        v[f"stale{year}"] = f"{clean.loc[clean.year.eq(year) & clean.reason.eq('missing_or_stale_core'), 'count'].iloc[0]:,}"
    others = [100 * kept[y] / total[y] for y in (2020, 2021, 2022, 2023)]
    v["keep_lo"], v["keep_hi"] = f"{min(others):.1f}%", f"{max(others):.1f}%"
    schema = csv("phase03/canonical_schema.csv")
    feats = schema[schema.role.eq("model_feature")]
    v["features"] = len(feats)
    for name, count in feats.source_group.value_counts().items():
        v["n_" + name.lower()] = count
    roles = [("Training", "train", "2019–2021"), ("Validation", "validation", "2022"),
             ("Calibration", "calibration", "2023"), ("Final test", "final", "2024")]
    rows, sums = [], np.zeros(3, int)
    for label, role, years in roles:
        part = rec[rec.role.eq(role)]
        n = int(part["rows"].sum())
        active = int(part.loc[part.purge_reason.isna(), "rows"].sum())
        rows.append([label, years, f"{n:,}", f"{n - active:,}", f"{active:,}"])
        sums += [n, n - active, active]
        v["active_" + role] = f"{active:,}"
    rows.append(["Total", "2019–2024", *(f"{x:,}" for x in sums)])
    v["purged"], v["active"] = f"{sums[1]:,}", f"{sums[2]:,}"
    t["data"] = table(["Role", "Sale years", "Cleaned", "Purged", "Active"], rows)
    target = csv("phase03/target_transformations.csv").set_index("Unnamed: 0") if "Unnamed: 0" in csv(
        "phase03/target_transformations.csv") else pd.read_csv(R / "phase03/target_transformations.csv", index_col=0)
    v["skew_raw"], v["skew_log"], v["skew_bc"] = (f"{target.loc[x, 'skewness']:.2f}"
                                               for x in ("raw_usd", "log1p_usd", "box_cox"))
    v["median_price"], v["mean_price"] = usd(target.loc["raw_usd", "50%"]), usd(target.loc["raw_usd", "mean"])
    v["max_price"] = f"${target.loc['raw_usd', 'max'] / 1e6:.1f} million"
    # Preprocessing
    p = csv("phase05/preprocessing_pooled.csv")
    base = p[p.indicators.eq(False) & p.categorical_missing.eq("constant")]
    for model in ("catboost", "ridge", "tree"):
        for imputer in ("median", "mean"):
            row = base[base.model.eq(model) & base.imputer.eq(imputer) & base.encoder.eq("onehot")]
            v[f"imp_{model}_{imputer}"] = f"{row.rmsle.iloc[0]:.4f}"
    freq = base[base.model.eq("ridge") & base.encoder.str.contains("freq")]
    v["freq_ridge"] = f"{freq.rmsle.iloc[0]:.4f}"
    tp = csv("phase05/target_pooled.csv").set_index(["model", "target"]).rmsle
    for model in ("catboost", "ridge"):
        for label in ("raw", "log1p", "boxcox"):
            v[f"tgt_{model}_{label}"] = f"{tp[model, label]:.4f}"
    col = csv("phase05/fold_collinearity.csv").query("fold == 1").set_index("feature")
    v["vif_lot"], v["vif_bld"] = f"{col.vif['lotarea']:.1f}", f"{col.vif['bldgarea']:.1f}"
    out = csv("phase09/outlier_lotfront_audit.csv").set_index("variant")
    v["bad_pred"] = f"${out.loc['ridge_boxcox_uncapped_raw', 'row_a76deff_pred_usd'] / 1e9:.1f} billion"
    v["bad_actual"] = usd(out.loc["ridge_boxcox_uncapped_raw", "row_a76deff_actual_usd"])
    # Validation designs (LightGBM)
    s = csv("phase07/validation_summary.csv").query("model == 'lightgbm'")
    for scheme in ("random", "chronological_ratio"):
        part = s[s.scheme.eq(scheme)].rmsle
        v[f"val_{scheme}"] = f"{part.min():.3f}–{part.max():.3f}"
    v["val_2022"] = f"{s[s.scheme.eq('calendar_primary')].rmsle.iloc[0]:.3f}"
    # Development benchmark
    cv = csv("cv_benchmark.csv")
    oof, dev = (cv[cv.partition.eq(x)].set_index("model") for x in ("oof", "independent_2022"))
    v["n_oof"], v["n_2022"] = f"{oof['rows'].gbm:,}", f"{dev['rows'].gbm:,}"
    t["benchmark"] = table(["Model", "OOF RMSLE", "2022 RMSLE", "MAE", "RMSE", "MdAPE", "R²"], [
        [NAMES[m], f"{oof.rmsle[m]:.4f}", f"{dev.rmsle[m]:.4f}", k(dev.mae[m]), k(dev.rmse[m]),
         f"{dev.mdape_pct[m]:.1f}%", f"{dev.r2[m]:.3f}"] for m in NINE + BASE])
    for m in ("gbm", "comparables", "ridge", "lightgbm", "forest", "pca_ridge", "tree", "adaboost", "local_median"):
        v["oof_" + m], v["dev_" + m] = f"{oof.rmsle[m]:.4f}", f"{dev.rmsle[m]:.4f}"
    v["search"] = js("phase07/verification.json")["search_fits"]
    # PCA
    pca = csv("phase07/pca_pooled.csv").astype({"threshold": str}).set_index(["model", "threshold"]).rmsle
    t["pca"] = table(["Model", "No PCA", "99% variance", "95% variance", "90% variance"], [
        [NAMES[m], *(f"{pca[m, x]:.4f}" for x in ("off", "0.99", "0.95", "0.9"))] for m in ("ridge", "lightgbm", "tree")])
    sweep = csv("pca_sweep.csv").astype({"threshold": str})
    sweep = sweep[sweep.model.eq("ridge")]
    for x in ("0.9", "0.95", "0.99"):
        c = sweep[sweep.threshold.eq(x)].components
        v["pc" + x.replace("0.", "")] = f"{int(c.min())}–{int(c.max())}"
    # Ensembles
    e = csv("ensemble_candidates.csv").set_index("candidate")
    labels = {"huber_log_stack_top5": "Huber stack, five models", "huber_log_stack_all9": "Huber stack, all nine",
              "ridge_log_stack_top5": "Ridge stack, five models", "simplex_rmsle_log_top5": "Constrained weights, five models",
              "huber_log_stack_boost4": "Huber stack, four boosters", "equal_top5_tree_log": "Equal weights, five models",
              "single_gbm": "Gradient Boosting alone"}
    c = csv("phase11/candidate_comparison.csv")
    c = c[c["mode"].eq("full")].set_index(["candidate", "period"])
    final = "geometry_acs_reduced_no_lightgbm"
    rows = [["Final four-model stack", f"{c.rmsle[final, 'nested_oof']:.4f}", f"{c.rmsle[final, '2022_context']:.4f}",
             k(c.mae[final, "2022_context"]), f"{c.r2[final, '2022_context']:.3f}"]]
    rows += [[label, f"{e.nested_oof_rmsle[x]:.4f}", f"{e.v22_rmsle[x]:.4f}", k(e.v22_mae[x]), f"{e.v22_r2[x]:.3f}"]
             for x, label in labels.items()]
    t["ensemble"] = table(["Combination", "Nested OOF RMSLE", "2022 RMSLE", "2022 MAE", "2022 R²"], rows)
    for key, cand in (("final", final), ("acs4", "acs_reduced_no_lightgbm"), ("acs5", "acs_reduced_top5"), ("top5", "top5"),
                      ("recency", "recency_" + final)):
        v[f"nest_{key}"], v[f"ctx_{key}"] = f"{c.rmsle[cand, 'nested_oof']:.4f}", f"{c.rmsle[cand, '2022_context']:.4f}"
    v["nest_boost4"] = f"{e.nested_oof_rmsle['huber_log_stack_boost4']:.4f}"
    policy = json.loads((ROOT / "models/nyc/phase11/fitted_policy.json").read_text())
    lock = js("selection_lock.json")
    weights = dict(zip(lock["constituents"], policy["meta"]["weights"]))
    for m, w in weights.items():
        v["w_" + m] = f"{w:.3f}"
    v["intercept"] = f"{policy['meta']['intercept']:.3f}"
    v["lock_rows"], v["lock_features"] = f"{lock['training_rows']:,}", len(lock["feature_order"])
    vif = csv("phase09/ensemble_constituent_vif.csv").set_index("constituent").vif_log1p_oof
    v["vif_lgb"], v["vif_min"], v["vif_max"] = f"{vif['lightgbm']:.1f}", f"{vif.min():.1f}", f"{vif.max():.1f}"
    rc = csv("phase08/residual_correlation.csv").query("scale == 'log1p'").set_index(["model_i", "model_j"]).correlation
    v["cor_xl"], v["cor_gr"], v["cor_ga"] = (f"{rc[a, b]:.3f}" for a, b in (
        ("xgboost", "lightgbm"), ("gbm", "ridge"), ("gbm", "adaboost")))
    # Ablation and selection
    a = csv("ablation_groups.csv").query("partition == 'independent_2022'").set_index(["model", "condition"]).rmsle
    ci = csv("phase09/ablation_paired_intervals.csv")
    for key, m, cond in (("acs_ridge", "ridge", "minus_acs_tract_context"), ("acs_gbm", "gbm", "minus_acs_tract_context"),
                         ("size_gbm", "gbm", "minus_size_and_units"), ("loc_gbm", "gbm", "minus_location_coords"),
                         ("both_gbm", "gbm", "minus_location_and_acs"), ("ratio_gbm", "gbm", "minus_engineered_ratios"),
                         ("acs_stack", "huber_log_stack_top5", "minus_acs_tract_context")):
        v["ab_" + key] = f"{a[m, cond] - a[m, 'full_59']:+.4f}"
    fs = csv("feature_selection.csv").query("partition == 'independent_2022' and tuned_for_subset == False")
    fsp = fs.drop_duplicates(["model", "k"]).set_index(["model", "k"]).rmsle
    for n in (10, 50, 59):
        v[f"fs_lgb_{n}"], v[f"fs_gbm_{n}"] = f"{fsp['lightgbm', n]:.4f}", f"{fsp['gbm', n]:.4f}"
    drift = csv("phase09/covariate_drift_psi.csv").query("base_period == '2019' or base_period == 2019")
    drift = drift[drift.compare_period.astype(str).eq("2022")].set_index("variable")
    v["psi_rent"], v["psi_price"] = f"{drift.psi['tract_median_gross_rent']:.3f}", f"{drift.psi['sale_price']:.3f}"
    v["med19"], v["med22"] = usd(drift.base_median["sale_price"]), usd(drift.compare_median["sale_price"])
    # Robustness, learning curve, location, efficiency, importance
    ro = csv("robustness.csv").astype({"perturbation_level": str}).set_index(
        ["perturbation_kind", "perturbation_level", "model"])
    for key, kind, level in (("miss", "random_missingness", "0.3"), ("noise", "numeric_noise", "0.2")):
        for m, short in (("huber_log_stack_top5", "stack"), ("gbm", "gbm"), ("ridge", "ridge"), ("catboost", "cat")):
            v[f"rb_{key}_{short}"] = f"{ro.delta_rmsle[kind, level, m]:+.4f}"
    v["rb_ridge_noise"] = f"{ro.rmsle['numeric_noise', '0.2', 'ridge']:.3f}"
    v["rb_area"] = f"{ro.delta_rmsle['single_key_missing', 'bldgarea', 'huber_log_stack_top5']:+.4f}"
    v["rb_acs"] = f"{ro.delta_rmsle['group_missingness', 'acs_tract_context', 'huber_log_stack_top5']:+.4f}"
    g = csv("phase10/geographic_shift_summary.csv").query("model == 'lightgbm'")
    for scheme in ("spatial_block_groupkfold", "leave_borough_out"):
        v["geo_" + scheme] = f"{g[g.scheme.eq(scheme)].rmsle.mean():.3f}"
    gm = g[g.scheme.eq("future_unseen_borough")].set_index("fold").rmsle
    v["geo_man"], v["geo_bk"] = f"{gm['manhattan']:.3f}", f"{gm['brooklyn']:.3f}"
    lc = csv("learning_curve.csv")
    recent = lc[lc.sampling_scheme.eq("chronological_most_recent") & lc.train_rows.eq(12726)].set_index("model").rmsle
    v["lc_lgb"], v["lc_ridge"] = f"{recent['lightgbm']:.4f}", f"{recent['ridge']:.4f}"
    grow = lc[lc.sampling_scheme.eq("nested_stratified") & lc.availability_status.eq("AVAILABLE") & lc.model.eq("gbm")]
    v["lc_gbm_small"], v["lc_small_n"] = f"{grow.sort_values('train_rows').rmsle.iloc[0]:.4f}", f"{grow.train_rows.min():,}"
    ef = csv("efficiency.csv").set_index("model")
    order = ["huber_log_stack_top5", "huber_log_stack_boost4", *NINE]
    lab = {"huber_log_stack_top5": "Five-model stack", "huber_log_stack_boost4": "Four-booster stack", **NAMES}
    size = lambda mb: f"{mb:.3f}" if mb < 0.0995 else f"{mb:.2f}"
    t["efficiency"] = table(["Model", "Training (s)", "Prediction (ms)", "Size (MB)", "2022 RMSLE"], [
        [lab[m], f"{ef.train_fit_seconds[m]:.2f}", f"{ef.warm_single_p50_ms[m]:.1f}", size(ef.total_serving_mb[m]),
         f"{ef.rmsle[m]:.4f}"] for m in order])
    v["size_cut"] = f"{100 * (1 - ef.total_serving_mb['huber_log_stack_boost4'] / ef.total_serving_mb['huber_log_stack_top5']):.1f}%"
    v["size_cost"] = f"{ef.rmsle['huber_log_stack_boost4'] - ef.rmsle['huber_log_stack_top5']:.4f}"
    im = csv("phase10/importance.csv").query("scope == 'domain_group_block' and model == 'huber_log_stack_top5'")
    im = im.set_index("feature_or_group").mean_delta_rmsle
    v["im_size"], v["im_acs"], v["im_loc"] = (f"{im[x]:.3f}" for x in ("size_and_units", "acs_tract_context", "location_coords"))
    # Final test
    f = csv("final_benchmark.csv").set_index("model")
    seg = csv("final_segment_errors.csv").query("model == 'locked_ensemble'").set_index(["group", "segment"])
    show = ["locked_ensemble", "limited_gbm", "stack_top5", "stack_boost4", "forest", "catboost", "xgboost", "lightgbm",
            "gbm", "ridge", "pca_ridge", "tree", "adaboost", "comparables", "local_median", "global_median",
            "global_mean", "core_ols"]
    t["final"] = table(["Model", "RMSLE", "MAE", "RMSE", "MdAPE", "R²", "Mean bias"], [
        [NAMES[m], f"{f.rmsle[m]:.4f}", k(f.mae[m]), k(f.rmse[m]), f"{f.mdape_pct[m]:.1f}%", f"{f.r2[m]:.3f}", k(f.bias[m])]
        for m in show])
    v["n_final"], lo = f"{f['rows'].locked_ensemble:,}", f.loc["locked_ensemble"]
    v["f_rmsle"], v["f_mae"], v["f_rmse"], v["f_mdape"], v["f_r2"], v["f_bias"], v["f_mape"] = (
        f"{lo.rmsle:.4f}", usd(lo.mae), usd(lo.rmse), f"{lo.mdape_pct:.2f}%", f"{lo.r2:.4f}", usd(lo.bias), f"{lo.mape_pct:.1f}%")
    v["f_count"], v["l_mae"], v["l_bias"] = len(f), usd(f.mae.limited_gbm), usd(f.bias.limited_gbm)
    v["gl_rmsle"], v["gl_mae"], v["cp_rmsle"], v["cp_mae"] = (f"{f.rmsle.limited_gbm:.4f}", usd(f.mae.limited_gbm),
                                                                f"{f.rmsle.comparables:.4f}", usd(f.mae.comparables))
    pc = csv("phase12/paired_comparisons.csv")
    pc = pc[pc.metric.eq("rmsle")]
    for key, m in (("lim", "limited_gbm"), ("comp", "comparables"), ("gbm", "gbm")):
        row = pc[((pc.model.eq(m) & pc.comparison.eq("locked_ensemble")) | (pc.model.eq("locked_ensemble") & pc.comparison.eq(m)))].iloc[0]
        sign = 1 if row.model == "locked_ensemble" else -1
        a1, b1 = sorted((sign * row.ci_lower, sign * row.ci_upper))
        v["ci_" + key] = f"{sign * row.difference:+.4f} (95% interval {a1:+.4f} to {b1:+.4f})"
    pick = [("Bronx", "borough", "bronx"), ("Brooklyn", "borough", "brooklyn"), ("Manhattan", "borough", "manhattan"),
            ("Queens", "borough", "queens"), ("Staten Island", "borough", "staten_island"),
            ("Up to $25,000", "actual_tail", "at_or_below_25k"), ("Above $2 million", "actual_tail", "above_2m")]
    cov = csv("final_interval_coverage.csv").set_index(["mode", "group", "segment"])
    t["segments"] = table(["2024 group", "Sales", "RMSLE", "MAE", "Median bias", "Full coverage", "Limited coverage"], [
        [label, f"{int(seg.loc[(gr, sg), 'rows']):,}", f"{seg.loc[(gr, sg), 'rmsle']:.3f}", k(seg.loc[(gr, sg), "mae"]),
         k(seg.loc[(gr, sg), "median_bias"]), f"{100 * cov.loc[('full', gr, sg), 'coverage']:.1f}%",
         f"{100 * cov.loc[('limited', gr, sg), 'coverage']:.1f}%"] for label, gr, sg in pick])
    cc = lambda mode, gr, sg: cov.loc[(mode, gr, sg)]
    v["cov_full"], v["cov_lim"] = (f"{100 * cc(m, 'overall', 'all').coverage:.2f}%" for m in ("full", "limited"))
    lux, low = cc("full", "actual_tail", "above_2m"), cc("full", "actual_tail", "at_or_below_25k")
    v["cov_lux"], v["n_lux"], v["above_lux"] = f"{100 * lux.coverage:.2f}%", f"{int(lux['rows']):,}", int(lux.above)
    v["miss_lux"], v["n_low"], v["cov_low"] = int(lux["rows"] - lux.covered), int(low["rows"]), int(low.covered)
    v["cov_man"], v["cov_bk"] = (f"{100 * cc('full', 'borough', b).coverage:.2f}%" for b in ("manhattan", "brooklyn"))
    v["cov_single"], v["cov_two"], v["cov_three"] = (f"{100 * cc('full', 'property_type', x).coverage:.2f}%"
                                                  for x in ("single_family", "two_family", "three_family"))
    v["lux_bias"], v["low_bias"] = (usd(seg.loc[("actual_tail", x), "median_bias"]) for x in ("above_2m", "at_or_below_25k"))
    v["q3"] = f"{int(seg.loc[('quarter', '2024Q3'), 'rows']):,}"
    v["tail_lo"], v["tail_hi"] = (f"{seg.loc[('actual_tail', x), 'rmsle']:.2f}" for x in ("bottom_1pct", "top_1pct"))
    v["tail_hi_mdape"] = f"{seg.loc[('actual_tail', 'top_1pct'), 'mdape_pct']:.1f}%"
    iv = json.loads((ROOT / "models/nyc/phase11/interval_parameters.json").read_text())
    v["q_full"], v["q_lim"], v["n_cal"] = f"{iv['full']['global']:.3f}", f"{iv['limited']['global']:.3f}", f"{iv['full']['rows']:,}"
    v["cal_man"] = iv["full"]["borough_rows"]["manhattan"]
    for year in range(2019, 2025):
        v[f"rows{year}"] = f"{kept[year]:,}"
    month = csv("phase09/temporal_monthly_stats.csv")
    month = month[month.ym.str[:4].isin(["2020", "2021", "2022"])]
    by_month = month.groupby(month.ym.str[5:])["count"].sum()
    names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
    for key, label in (("busy", by_month.idxmax()), ("quiet", by_month.idxmin())):
        v[key + "_month"], v[key + "_rows"] = names[int(label) - 1], f"{by_month[label]:,}"
    units = feats.units.value_counts()
    v["n_share"], v["n_cat"] = int(units["share"]), int(units["category"])
    allseg = csv("final_segment_errors.csv").set_index(["model", "segment"]).rmsle
    for key, m in (("final", "locked_ensemble"), ("top5", "stack_top5"), ("boost4", "stack_boost4"), ("gbm", "gbm"),
                   ("ada", "adaboost"), ("comp", "comparables")):
        v["lux_" + key], v["low_" + key] = f"{allseg[m, 'above_2m']:.3f}", f"{allseg[m, 'at_or_below_25k']:.3f}"
    pdp = csv("phase10/pdp_ice_ale.csv").query("model == 'huber_log_stack_top5' and feature == 'bldgarea'")
    pdp = pdp.sort_values("grid_index")
    first, last = pdp.iloc[0], pdp.iloc[-1]
    v["pdp_from"], v["pdp_to"] = f"{first.grid_value:,.0f}", f"{last.grid_value:,.0f}"
    v["pdp_low"], v["pdp_high"] = usd(first.pdp_median_usd), usd(last.pdp_median_usd)
    an = csv("final_anomalies.csv").query("mode == 'full' and group == 'overall'").iloc[0]
    v["an_above"], v["an_below"] = f"{an.diagnostic_above:,}", f"{an.diagnostic_below:,}"
    return v, t


def figures():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "hatch.linewidth": 0.6, "axes.prop_cycle": plt.cycler(color=["black"])})

    def save(fig, name):
        fig.tight_layout(pad=0.3, w_pad=1)
        fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white")
        plt.close(fig)

    base = ROOT / "data/processed/nyc/phase03/verified_v1"
    prices = pd.concat([pd.read_parquet(base / ("train" if y < 2022 else "validation") / f"{y}_targets.parquet",
                                        columns=["sale_price"]) for y in range(2019, 2023)]).sale_price
    q = csv("phase03/quarterly_market.csv")
    facts = pd.concat([pd.read_parquet(base / ("train" if y < 2022 else "validation") / f"{y}_targets.parquet")
                       for y in range(2019, 2023)])
    roles = pd.read_parquet(ROOT / "data/splits/phase04/verified/manifest.parquet",
                            columns=["transaction_id", "borough_name"], filters=[("sale_year", "<=", 2022)])
    boro = facts.merge(roles, on="transaction_id", validate="one_to_one").groupby("borough_name").sale_price.median() / 1e6
    boro = boro.sort_values()
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.7), gridspec_kw={"width_ratios": [1, 1.1, 1]})
    ax[0].hist(np.log10(prices), bins=70, color="#4C9AC7", edgecolor="#2B6C94", linewidth=0.2)
    ax[0].axvline(np.log10(prices.median()), color="#D1495B", ls="--", lw=1.3)
    ax[0].set(xlabel="log10 sale price (USD)", ylabel="Sales", title="(a) Sale prices")
    ax[1].plot(range(len(q)), q["median"] / 1000, "-o", color="#E07A1F", ms=3.5, lw=1.5)
    ax[1].set_xticks(range(0, len(q), 4), [str(a) for a in q.sale_year[::4]])
    ax[1].set(ylabel="Median price ($ thousands)", title="(b) Median by quarter")
    ax[2].barh([x.replace("_", " ").title() for x in boro.index], boro, color=["#2A9D8F", "#4C9AC7", "#8E6BBF", "#E9A23B", "#D1495B"])
    for i, value in enumerate(boro):
        ax[2].text(value + .08, i, f"{value:.2f}", va="center", fontsize=8)
    ax[2].set(xlabel="Median ($ millions)", title="(c) Median by borough", xlim=(0, boro.max() * 1.2))
    save(fig, "eda")

    a = csv("ablation_groups.csv").query("partition == 'independent_2022'").set_index(["model", "condition"]).rmsle
    conds = {"minus_size_and_units": "Size", "minus_location_coords": "Location", "minus_acs_tract_context": "Census",
             "minus_location_and_acs": "Location\n+ Census", "minus_zoning": "Zoning", "minus_engineered_ratios": "Area\nratios"}
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 1.9), gridspec_kw={"width_ratios": [1.5, 1]})
    for i, (m, hatch, shade) in enumerate((("ridge", "", "#E9A23B"), ("lightgbm", "", "#2A9D8F"), ("gbm", "", "#2F5D9B"))):
        ax[0].bar(np.arange(len(conds)) + (i - 1) * .27, [a[m, c] - a[m, "full_59"] for c in conds], .27,
                  hatch=hatch, color=shade, edgecolor="white", lw=.4, label=NAMES[m])
    ax[0].axhline(0, color="black", lw=.6)
    ax[0].set_xticks(range(len(conds)), conds.values())
    ax[0].set(ylabel="Change in 2022 RMSLE", title="(a) Error after removing a feature group")
    ax[0].set_ylim(-.003, .062)
    ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper center", columnspacing=1, handlelength=1.6)
    fs = csv("feature_selection.csv").query("partition == 'independent_2022' and tuned_for_subset == False")
    for m, ls, mk, tone in (("ridge", ":", "s", "#E9A23B"), ("lightgbm", "--", "^", "#2A9D8F"), ("gbm", "-", "o", "#2F5D9B")):
        part = fs[fs.model.eq(m)].drop_duplicates("k").sort_values("k")
        ax[1].plot(part.k, part.rmsle, color=tone, ls=ls, marker=mk, ms=4, lw=1.5, label=NAMES[m])
    ax[1].set(xlabel="Number of features kept", ylabel="2022 RMSLE", title="(b) Feature selection")
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "ablation")

    ro = csv("robustness.csv").astype({"perturbation_level": str})
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 1.7))
    style = (("huber_log_stack_top5", "Five-model stack", "-", "o", "#D1495B"), ("gbm", "Gradient Boosting", "--", "^", "#2F5D9B"),
             ("catboost", "CatBoost", "-.", "D", "#8E6BBF"), ("ridge", "Ridge", ":", "s", "#E9A23B"))
    for j, (kind, title) in enumerate((("random_missingness", "(a) Random missing values"), ("numeric_noise", "(b) Numeric noise"))):
        for m, label, ls, mk, tone in style:
            part = ro[ro.perturbation_kind.eq(kind) & ro.model.eq(m)].copy()
            part["x"] = part.perturbation_level.astype(float) * 100
            clean = ro[ro.perturbation_kind.eq("clean") & ro.model.eq(m)].rmsle.iloc[0]
            part = part.sort_values("x")
            ax[j].plot([0, *part.x], [clean, *part.rmsle], color=tone, ls=ls, marker=mk, ms=4, lw=1.5, label=label)
        ax[j].set(xlabel="Level (%)", ylabel="2022 RMSLE", title=title)
    ax[1].set_yscale("log")
    ax[1].set_yticks([.5, 1, 2], ["0.5", "1", "2"])
    ax[1].minorticks_off()
    ax[0].set_ylim(.425, .585)
    ax[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", columnspacing=1)
    save(fig, "robustness")
    Image.open(R / "phase12/figures/observed_vs_predicted.png").convert("RGB").save(FIG / "observed_predicted.png", dpi=(200, 200))
    Image.open(R / "phase12/figures/quarterly_residuals.png").convert("RGB").save(FIG / "quarterly.png", dpi=(200, 200))


if __name__ == "__main__":
    vals, tabs = values()
    figures()
    print(json.dumps(vals, indent=0))
    for name, text in tabs.items():
        print(f"\n## {name}\n{text}")
