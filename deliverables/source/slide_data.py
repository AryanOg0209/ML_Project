"""Write the saved results used by build_slides.js."""
import json
from pathlib import Path

import evidence as e

v, tables = e.values()
cv = e.csv("cv_benchmark.csv")
dev = cv[cv.partition.eq("independent_2022")].set_index("model").rmsle
pca = e.csv("phase07/pca_pooled.csv").astype({"threshold": str}).set_index(["model", "threshold"]).rmsle
ab = e.csv("ablation_groups.csv").query("partition == 'independent_2022'").set_index(["model", "condition"]).rmsle
ro = e.csv("robustness.csv").astype({"perturbation_level": str})
final = e.csv("final_benchmark.csv").set_index("model")
cov = e.csv("final_interval_coverage.csv").set_index(["mode", "group", "segment"])
order = [*e.NINE, "comparables", "local_median"]
order = sorted(order, key=lambda m: dev[m])
groups = {"minus_size_and_units": "Size", "minus_location_coords": "Location", "minus_acs_tract_context": "Census",
          "minus_location_and_acs": "Location + Census", "minus_zoning": "Zoning"}
levels = ["0.05", "0.1", "0.2", "0.3"]


def missing(model):
    part = ro[ro.model.eq(model)].set_index(["perturbation_kind", "perturbation_level"]).rmsle
    return [float(part["clean", "none"])] + [float(part["random_missingness", x]) for x in levels]


segments = [("All", "overall", "all"), ("Queens", "borough", "queens"), ("Staten Island", "borough", "staten_island"),
            ("Bronx", "borough", "bronx"), ("Brooklyn", "borough", "brooklyn"), ("Manhattan", "borough", "manhattan"),
            ("Above $2M", "actual_tail", "above_2m"), ("Up to $25k", "actual_tail", "at_or_below_25k")]
show = ["locked_ensemble", "limited_gbm", "forest", "gbm", "comparables", "local_median"]
data = {
    "v": v, "tables": tables,
    "bench": {"labels": [f"{e.NAMES[m]}: {dev[m]:.3f}" for m in order], "values": [float(dev[m]) for m in order]},
    "pca": {"labels": [f"{e.NAMES[m]}: {pca[m, 'off']:.3f} → {pca[m, '0.99']:.3f}" for m in ("ridge", "lightgbm", "tree")],
            "off": [float(pca[m, "off"]) for m in ("ridge", "lightgbm", "tree")],
            "on": [float(pca[m, "0.99"]) for m in ("ridge", "lightgbm", "tree")]},
    "ablation": {"labels": list(groups.values()), "series": {
        e.NAMES[m]: [float(ab[m, c] - ab[m, "full_59"]) for c in groups] for m in ("ridge", "lightgbm", "gbm")}},
    "missing": {"labels": ["0%", "5%", "10%", "20%", "30%"], "series": {
        "Five-model stack": missing("huber_log_stack_top5"), "Gradient Boosting": missing("gbm"),
        "CatBoost": missing("catboost")}},
    "final": {"labels": [f"{e.NAMES[m]}: ${final.mae[m] / 1000:,.0f}k" for m in show], "values": [float(final.mae[m]) / 1000 for m in show]},
    "coverage": {"labels": [f"{s[0]}: {100 * cov.loc[('full', s[1], s[2]), 'coverage']:.1f}%" for s in segments],
                 "values": [100 * float(cov.loc[("full", g, s), "coverage"]) for _, g, s in segments]},
}
Path(__file__).with_name("slide_data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
