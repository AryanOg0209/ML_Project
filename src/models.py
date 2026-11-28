"""Model zoo: every model is a full sklearn Pipeline (preprocessing + estimator),
paired with a hyperparameter search space for RandomizedSearchCV.

All estimators are single-threaded (n_jobs=1), so timing comparisons in the
efficiency analysis are fair. Parallelism happens across CV folds instead.
"""
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import RANDOM_STATE
from src.data import build_preprocessor

RS = RANDOM_STATE

# name -> (family, estimator factory, search space with keys relative to the estimator)
MODEL_SPECS = {
    "Ridge (baseline)": ("Linear", lambda: Ridge(),
                         {"alpha": loguniform(0.1, 100)}),
    "PCA + Ridge": ("PCA", lambda: Ridge(),
                    {"alpha": loguniform(0.1, 100)}),
    "Decision Tree": ("Tree", lambda: DecisionTreeRegressor(random_state=RS),
                      {"max_depth": randint(4, 20), "min_samples_leaf": randint(2, 30),
                       "min_samples_split": randint(2, 40), "max_features": [None, 0.7, 0.5]}),
    "Random Forest": ("Bagging", lambda: RandomForestRegressor(random_state=RS, n_jobs=1),
                      {"n_estimators": randint(200, 500), "max_features": ["sqrt", 0.2, 0.33, 0.5],
                       "min_samples_leaf": randint(1, 5), "max_depth": [None, 15, 25]}),
    "AdaBoost": ("Boosting", lambda: AdaBoostRegressor(
                     estimator=DecisionTreeRegressor(max_depth=4, random_state=RS), random_state=RS),
                 {"n_estimators": randint(100, 400), "learning_rate": loguniform(0.01, 1.0),
                  "loss": ["linear", "square"], "estimator__max_depth": randint(3, 8)}),
    "Gradient Boosting": ("Boosting", lambda: GradientBoostingRegressor(random_state=RS),
                          {"n_estimators": randint(300, 1200), "learning_rate": loguniform(0.01, 0.15),
                           "max_depth": randint(2, 6), "subsample": uniform(0.6, 0.4),
                           "min_samples_leaf": randint(3, 20), "max_features": ["sqrt", 0.3, None]}),
    "XGBoost": ("Boosting", lambda: XGBRegressor(random_state=RS, n_jobs=1, tree_method="hist"),
                {"n_estimators": randint(400, 1500), "learning_rate": loguniform(0.01, 0.15),
                 "max_depth": randint(2, 7), "subsample": uniform(0.6, 0.4),
                 "colsample_bytree": uniform(0.3, 0.7), "reg_lambda": loguniform(0.1, 10),
                 "min_child_weight": randint(1, 8)}),
    "LightGBM": ("Boosting", lambda: LGBMRegressor(random_state=RS, n_jobs=1, verbose=-1),
                 {"n_estimators": randint(400, 1500), "learning_rate": loguniform(0.01, 0.15),
                  "num_leaves": randint(6, 48), "min_child_samples": randint(5, 40),
                  "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
                  "colsample_bytree": uniform(0.3, 0.7), "reg_lambda": loguniform(0.01, 10)}),
    "CatBoost": ("Boosting", lambda: CatBoostRegressor(random_seed=RS, thread_count=1, verbose=0,
                                                       allow_writing_files=False),
                 {"iterations": randint(500, 1500), "learning_rate": loguniform(0.02, 0.15),
                  "depth": randint(4, 8), "l2_leaf_reg": loguniform(1, 10)}),
}


def make_pipeline(name: str, num_cols, cat_cols, params: dict | None = None,
                  pca_components=0.95) -> Pipeline:
    """Build preprocessing + (optional PCA) + estimator, with params already set."""
    family, factory, _ = MODEL_SPECS[name]
    steps = [("prep", build_preprocessor(num_cols, cat_cols))]
    if family == "PCA":
        steps.append(("pca", PCA(n_components=pca_components, random_state=RS)))
    steps.append(("model", factory()))
    pipe = Pipeline(steps)
    if params:
        pipe.set_params(**params)
    return pipe


def search_space(name: str) -> dict:
    family, _, space = MODEL_SPECS[name]
    grid = {f"model__{k}": v for k, v in space.items()}
    if family == "PCA":
        grid["pca__n_components"] = [10, 20, 30, 50, 75, 100, 0.90, 0.95, 0.99]
    return grid


def count_complexity(pipe: Pipeline) -> tuple[str, int]:
    """Rough structural size: tree nodes for tree models, coefficients for linear ones."""
    m = pipe.named_steps["model"]
    try:
        if hasattr(m, "coef_"):
            return "coefficients", int(m.coef_.size)
        if hasattr(m, "tree_"):
            return "tree nodes", int(m.tree_.node_count)
        if isinstance(m, (RandomForestRegressor, AdaBoostRegressor)):
            return "tree nodes", int(sum(e.tree_.node_count for e in m.estimators_))
        if isinstance(m, GradientBoostingRegressor):
            return "tree nodes", int(sum(e[0].tree_.node_count for e in m.estimators_))
        if isinstance(m, XGBRegressor):
            return "tree nodes", int(len(m.get_booster().trees_to_dataframe()))
        if isinstance(m, LGBMRegressor):
            info = m.booster_.dump_model()["tree_info"]
            return "tree nodes", int(sum(2 * t["num_leaves"] - 1 for t in info))
        if isinstance(m, CatBoostRegressor):  # symmetric (oblivious) trees
            return "tree nodes", int(m.tree_count_ * (2 ** (m.get_params()["depth"] + 1) - 1))
    except Exception:  # complexity is informational only
        pass
    return "n/a", 0
