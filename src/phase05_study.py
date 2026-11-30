"""Fold-local Phase 05 experiments over the frozen NYC development cohort."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import inv_boxcox
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.phase03_clean import digest
from src.phase04_verify import verify

ROOT = Path("data/processed/nyc/phase03/verified_v1")
SPLITS = Path("data/splits/phase04/verified")
AUDIT = Path("reports/phase04/deterministic_verification.json")
REPORTS = Path("reports/phase05")
CACHE = Path("data/processed/nyc/phase05/cache")
SEED = 42


class Frequencies(TransformerMixin, BaseEstimator):
    """Nominal values mapped to training frequencies, unknown to zero."""

    def fit(self, X, y=None):
        self.tables_ = [pd.Series(col).value_counts(normalize=True) for col in np.asarray(X).T]
        return self

    def transform(self, X):
        return np.column_stack([pd.Series(col).map(table).fillna(0).to_numpy()
                                for col, table in zip(np.asarray(X).T, self.tables_, strict=True)])


def development(root=ROOT, splits=SPLITS):
    """Read only training and independent validation, with checksum anchors."""
    proof = verify(splits)
    anchor = json.loads(AUDIT.read_text(encoding="utf-8-sig"))
    if proof["sha256"] != anchor["sha256"]:
        raise ValueError("Split manifests differ from the approved checkpoint")
    cleaned = json.loads(Path("reports/phase03/verification.json").read_text(encoding="utf-8"))
    X, y = [], []
    for year in range(2019, 2023):
        role = "train" if year < 2022 else "validation"
        for kind, out in (("features", X), ("targets", y)):
            relative = f"{role}/{year}_{kind}.parquet"
            file = root / relative
            if digest(file) != cleaned["sha256"][relative]:
                raise ValueError(f"Development source failed checksum: {relative}")
            out.append(pd.read_parquet(file).set_index("transaction_id"))
    X = pd.concat(X, verify_integrity=True)
    y = pd.concat(y, verify_integrity=True)["sale_price"]
    if not X.index.equals(y.index) or not y.gt(0).all() or "sale_price" in X:
        raise ValueError("Development observations do not match clean price labels")
    schema = pd.read_csv(root / "canonical_schema.csv")
    categorical = list(schema.loc[schema.role.eq("model_feature") & schema.type.eq("categorical"), "feature"])
    meta = pd.read_parquet(splits / "manifest.parquet", columns=["transaction_id","sale_year","sale_date",
                            "property_type","borough_name","property_hash","price_segment"]).set_index("transaction_id")
    folds = pd.read_parquet(splits / "folds.parquet")
    return X, y, meta.loc[X.index], categorical, folds


def normalized(X, categorical):
    out = X.copy()
    for field in categorical:
        out[field] = out[field].astype("string").astype(object)
    return out.replace({pd.NA: np.nan})


def preprocessor(X, categorical, strategy, encoding, indicators=False, categorical_missing="constant"):
    numerical = [c for c in X if c not in categorical]
    numeric = make_pipeline(SimpleImputer(strategy=strategy, add_indicator=indicators, keep_empty_features=True),
                            StandardScaler())
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=10) if encoding == "onehot" else Frequencies()
    category = make_pipeline(SimpleImputer(strategy=categorical_missing, fill_value="__MISSING__",
                                           keep_empty_features=True), encoder)
    return ColumnTransformer([("numeric", numeric, numerical), ("category", category, categorical)])


def transform_target(y, mode):
    if mode == "raw":
        return y, lambda p: np.maximum(np.asarray(p), 0)
    if mode == "log1p":
        return np.log1p(y), lambda p: np.expm1(np.maximum(np.asarray(p), 0))
    if mode != "boxcox" or (np.asarray(y) <= 0).any():
        raise ValueError("Box–Cox requires positive training labels")
    values, power = stats.boxcox(np.asarray(y))
    def inverse(p):
        raw = np.maximum(np.asarray(p), (1e-9 - 1) / power) if power > 0 else np.asarray(p)
        if power < 0:
            raw = np.minimum(raw, (1e-9 - 1) / power)
        return inv_boxcox(raw, power)
    return values, inverse


def original_metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if p.shape != y.shape or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid or misaligned predictions")
    e = p - y
    log_error = np.log1p(p)-np.log1p(y)
    return {"rows":len(y),"rmsle":float(np.sqrt(np.mean(log_error**2))),
            "rmse":float(np.sqrt(np.mean(e**2))),"mae":float(np.mean(abs(e))),
            "bias":float(e.mean()),"zero_predictions":int((p==0).sum()),
            "dollar_abs_residual_fitted_spearman":float(stats.spearmanr(abs(e),p).statistic),
            "log_abs_residual_fitted_spearman":float(stats.spearmanr(abs(log_error),p).statistic)}


def execute(Xtr, ytr, Xval, categorical, recipe):
    strategy, encoding, indicators, categorical_missing, model, target = recipe
    yt, inverse = transform_target(ytr, target)
    if encoding == "native":
        def as_native(frame):
            data = frame.copy()
            data[categorical] = data[categorical].fillna("__MISSING__").astype(str)
            return data
        tr, va = as_native(Xtr), as_native(Xval)
        est = CatBoostRegressor(iterations=220, depth=6, learning_rate=.08, random_seed=SEED,
                                verbose=False, thread_count=2, allow_writing_files=False,
                                cat_features=categorical)
    else:
        prep = preprocessor(Xtr, categorical, strategy, encoding, indicators, categorical_missing)
        tr, va = prep.fit_transform(Xtr), prep.transform(Xval)
        est = {"ridge":Ridge(alpha=10, solver="lsqr"),
               "tree":DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=SEED),
               "catboost":CatBoostRegressor(iterations=220,depth=6,learning_rate=.08,random_seed=SEED,
                                            verbose=False,thread_count=2,allow_writing_files=False)}[model]
    return inverse(est.fit(tr, yt).predict(va)), tr.shape[1]


def recipes():
    for model in ("ridge","tree","catboost"):
        for strategy, flags, category in (("median",False,"constant"),("mean",False,"constant"),
                                          ("median",True,"constant"),("median",False,"most_frequent")):
            yield (strategy,"onehot",flags,category,model,"log1p")
    yield ("median","frequency",False,"constant","ridge","log1p")
    yield ("native","native",False,"constant","catboost","log1p")
    for model in ("ridge","catboost"):
        for target in ("raw","boxcox"):
            yield ("median","onehot",False,"constant",model,target)


def compare(X, y, meta, categorical, folds, split_hash, study):
    result, segments = [], []
    for name, fold in folds.groupby("fold", sort=True):
        train = fold.loc[fold.assignment.eq("train"),"transaction_id"].tolist()
        val = fold.loc[fold.assignment.eq("validation"),"transaction_id"].tolist()
        Xtr, Xval = X.loc[train], X.loc[val]
        for recipe in recipes():
            if study == "target" and not (recipe[4] in ("ridge","catboost") and recipe[:4]==("median","onehot",False,"constant")):
                continue
            if study == "preprocess" and recipe[-1] != "log1p":
                continue
            key = sha256(json.dumps([split_hash,digest(Path(__file__)),name,recipe],sort_keys=True).encode()).hexdigest()
            out = CACHE / f"{key}.parquet"
            sidecar = CACHE / f"{key}.json"
            if out.exists() and sidecar.exists():
                record = json.loads(sidecar.read_text())
                data = pd.read_parquet(out)
                if digest(out)!=record["prediction_sha256"] or data.transaction_id.tolist()!=val:
                    raise ValueError("Cached predictions failed integrity or ID checks")
                prediction = data.prediction.to_numpy()
                seconds, dimensions = record["seconds"], record["dimensions"]
            else:
                start = perf_counter()
                prediction, dimensions = execute(Xtr,y.loc[train],Xval,categorical,recipe)
                seconds = perf_counter()-start
                original_metrics(y.loc[val],prediction)
                temp = out.with_suffix(".tmp")
                pd.DataFrame({"transaction_id":val,"prediction":prediction}).to_parquet(temp,index=False)
                temp.replace(out)
                sidecar.write_text(json.dumps({"seconds":seconds,"dimensions":dimensions,"prediction_sha256":digest(out)}))
            row = dict(zip(("imputer","encoder","indicators","categorical_missing","model","target"),recipe))
            row.update(fold=name,train_rows=len(train),dimensions=dimensions,seconds=seconds)
            result.append({**row,**original_metrics(y.loc[val],prediction)})
            branch = pd.DataFrame({"actual":y.loc[val].values,"prediction":prediction,
                                   "segment":meta.loc[val,"price_segment"].astype(str).values})
            for segment, block in branch.groupby("segment"):
                if len(block)>1:
                    segments.append({**row,"price_segment":segment,**original_metrics(block.actual,block.prediction)})
            print(name,recipe,round(seconds,3),flush=True)
    return pd.DataFrame(result),pd.DataFrame(segments)


def masking(X, categorical, meta, folds):
    records = []
    for name, fold in folds.groupby("fold",sort=True):
        tr = X.loc[fold.loc[fold.assignment.eq("train"),"transaction_id"]]
        va = X.loc[fold.loc[fold.assignment.eq("validation"),"transaction_id"]]
        groups = meta.loc[va.index]
        high = (groups.property_type.ne("single_family").astype(int) +
                groups.borough_name.eq("queens").astype(int) + groups.sale_date.dt.quarter.eq(4).astype(int))
        for field in X:
            population = va[field].dropna()
            if len(population)<2 or tr[field].count()==0:
                continue
            for rate in (.05,.10,.20):
                for pattern in ("uniform","cohort_weighted"):
                    weights = (1+3*high.loc[population.index]).to_numpy(dtype=float) if pattern!="uniform" else None
                    if weights is not None:
                        weights /= weights.sum()
                    rng = np.random.default_rng(SEED)
                    ids = rng.choice(population.index,size=max(1,int(len(population)*rate)),replace=False,p=weights)
                    observed = population.loc[ids]
                    masked = population.copy()
                    masked.loc[ids] = np.nan
                    values = tr[field].dropna()
                    choices = ({"mode":values.mode().iloc[0],"explicit_missing":"__MISSING__"} if field in categorical
                               else {"median":values.median(),"mean":values.mean()})
                    for method, value in choices.items():
                        reconstructed = masked.fillna(value).loc[ids]
                        if field in categorical:
                            metrics = {"accuracy":(observed==reconstructed).mean()}
                        else:
                            error = observed.astype(float)-reconstructed.astype(float)
                            metrics = {"mae":abs(error).mean(),"rmse":np.sqrt((error**2).mean())}
                        records.append({"fold":name,"feature":field,"rate":rate,"pattern":pattern,
                                        "method":method,"masked_rows":len(observed),**metrics})
    return pd.DataFrame(records)


def run(study):
    REPORTS.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    X,y,meta,categorical,folds = development()
    folds = folds[folds.scheme.eq("expanding_primary")]
    X = normalized(X,categorical)
    if study in ("preprocess","all"):
        masking(X,categorical,meta,folds).to_csv(REPORTS/"masking_reconstruction.csv",index=False)
        scores,segments = compare(X,y,meta,categorical,folds,digest(SPLITS/"folds.parquet"),"preprocess")
        scores.to_csv(REPORTS/"imputation_comparison.csv",index=False)
        scores.to_csv(REPORTS/"encoding_comparison.csv",index=False)
        segments.to_csv(REPORTS/"preprocess_by_price_segment.csv",index=False)
    if study in ("target","all"):
        scores,segments = compare(X,y,meta,categorical,folds,digest(SPLITS/"folds.parquet"),"target")
        scores.to_csv(REPORTS/"target_comparison.csv",index=False)
        segments.to_csv(REPORTS/"target_by_price_segment.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",choices=("preprocess","target","all"),default="all")
    run(parser.parse_args().study)
