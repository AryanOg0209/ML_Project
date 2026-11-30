"""Versioned Phase 07 model families and bounded randomized trial recipes."""
from itertools import product

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import loguniform
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterSampler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

NAMES = ("ridge", "pca_ridge", "tree", "forest", "adaboost", "gbm", "xgboost", "lightgbm", "catboost")
TRIALS = 15
SEEDS = (42, 7, 123)
THREADS = 2


def grid(name):
    tree = {"max_depth": [3, 6, 10, 15], "min_samples_leaf": [4, 12, 30, 60],
            "min_samples_split": [8, 20, 50], "max_features": [.6, .85, 1.]}
    boosting = {"n_estimators": [35, 60, 95], "learning_rate": [.04, .08, .14]}
    return {
        "ridge": {"alpha": loguniform(.03,1200)},
        "pca_ridge": {"alpha": loguniform(.03,1200), "variance": [.90,.95,.99]},
        "tree": {**tree, "ccp_alpha": [0., .000001, .00001]},
        "forest": {"n_estimators": [25,40,65], "bootstrap": [True,False],
                   "max_depth": [6,10,14,18], "max_features": [.35,.55,.8],
                   "min_samples_leaf": [5,12,25]},
        "adaboost": {**boosting, "loss": ["linear","square","exponential"], "base_depth": [2,3,5]},
        "gbm": {**boosting, "max_depth":[2,3,5], "min_samples_leaf":[8,20,45],
                "subsample":[.65,.85,1.], "loss":["squared_error","huber","absolute_error"]},
        "xgboost": {**boosting, "max_depth":[3,5,7], "subsample":[.65,.85,1.],
                    "colsample_bytree":[.55,.8,1.], "min_child_weight":[2,6,15],
                    "reg_alpha":[0.,.01,.1], "reg_lambda":[.3,1.,4.]},
        "lightgbm": {**boosting, "shape": list(product([3,5,7],[7]))+[(5,15),(5,25),(7,31),(7,48)],
                     "min_child_samples":[10,25,50], "subsample":[.65,.85,1.],
                     "colsample_bytree":[.55,.8,1.], "reg_alpha":[0.,.01,.1], "reg_lambda":[.3,1.,4.]},
        "catboost": {"iterations":[45,75,115], "learning_rate":[.05,.09,.15],
                     "depth":[4,6,8], "l2_leaf_reg":[2.,6.,15.]},
    }[name]


def recipes(name):
    return list(ParameterSampler(grid(name),n_iter=TRIALS,random_state=SEEDS[0]))


def estimator(name, values, seed=42, native_fields=()):
    params = dict(values)
    params.pop("variance", None)
    if name in {"ridge", "pca_ridge"}:
        return Ridge(solver="lsqr", **params)
    if name == "tree":
        return DecisionTreeRegressor(random_state=seed, **params)
    if name == "forest":
        return RandomForestRegressor(random_state=seed, n_jobs=THREADS, **params)
    if name == "adaboost":
        tree = DecisionTreeRegressor(max_depth=params.pop("base_depth"), min_samples_leaf=15,random_state=seed)
        return AdaBoostRegressor(estimator=tree,random_state=seed,**params)
    if name == "gbm":
        return GradientBoostingRegressor(random_state=seed,**params)
    if name == "xgboost":
        return XGBRegressor(tree_method="hist", objective="reg:squarederror", n_jobs=THREADS,random_state=seed,**params)
    if name == "lightgbm":
        depth, leaves = params.pop("shape")
        return LGBMRegressor(max_depth=depth,num_leaves=leaves,subsample_freq=1, verbosity=-1,
                             n_jobs=THREADS,random_state=seed,force_col_wise=True,**params)
    if name == "catboost":
        return CatBoostRegressor(verbose=False,allow_writing_files=False,thread_count=THREADS,
                                 random_seed=seed,cat_features=list(native_fields) or None,**params)
    raise ValueError(f"Unknown model {name}")
