"""Compare fold-local group imputation, area interactions and OOF smearing."""
import numpy as np
import pandas as pd

from src.phase05_study import REPORTS, development, execute, normalized, original_metrics


def interactions(X):
    return X.assign(building_to_lot_area=X.bldgarea / X.lotarea.where(X.lotarea.gt(0)),
                    lot_frontage_times_depth=X.lotfront * X.lotdepth)


def run():
    X, y, meta, cats, manifest = development()
    X = normalized(X, cats)
    cols = ["borough_name", "property_type"]
    numeric = X.columns.difference(cats).tolist()
    recipe = ("median", "onehot", False, "constant", "ridge", "log1p")
    records = []
    prior = pd.Series(dtype=float)
    for name, fold in manifest[manifest.scheme.eq("expanding_primary")].groupby("fold"):
        train = fold.loc[fold.assignment.eq("train"), "transaction_id"]
        val = fold.loc[fold.assignment.eq("validation"), "transaction_id"]
        tr, va = X.loc[train], X.loc[val]
        base, _ = execute(tr, y.loc[train], va, cats, recipe)
        grouped = tr[numeric].join(meta[cols]).groupby(cols, dropna=False)[numeric]
        statistics = grouped.median().where(grouped.count().ge(20))

        def fill(frame):
            keys = pd.MultiIndex.from_frame(meta.loc[frame.index, cols])
            local = statistics.reindex(keys).set_axis(frame.index)
            result = frame.copy()
            result[numeric] = frame[numeric].fillna(local)
            return result

        group, _ = execute(fill(tr), y.loc[train], fill(va), cats, recipe)
        engineered, _ = execute(interactions(tr), y.loc[train], interactions(va), cats, recipe)
        predictions = {"common": base, "group_median": group, "area_interactions": engineered}
        eligible = prior.loc[prior.index.intersection(train)]
        if len(eligible):
            predictions["earlier_oof_smearing"] = np.maximum((base + 1) * np.exp(eligible).mean() - 1, 0)
        for variant, prediction in predictions.items():
            records.append({"fold": name, "variant": variant, "prior_residuals": len(eligible),
                            **original_metrics(y.loc[val], prediction)})
        errors = pd.Series(np.log1p(y.loc[val].values)-np.log1p(base), index=val)
        prior = pd.concat([prior, errors], verify_integrity=True)
    pd.DataFrame(records).to_csv(REPORTS/"supplemental_comparison.csv", index=False)


if __name__ == "__main__":
    run()
