"""Data loading, cleaning, feature engineering and train/test split for Ames Housing.

Two layers of preprocessing:
  1. `featurize()`: deterministic, row-wise transformations (no statistics learned
     from data), so it's safe to apply before splitting and reusable in the UI.
  2. `build_preprocessor()`: an sklearn ColumnTransformer (imputation, scaling,
     one-hot) that is FIT ON TRAINING DATA ONLY inside every model pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RAW_CSV, RANDOM_STATE, TEST_SIZE

TARGET = "SalePrice"

# ---------------------------------------------------------------- column groups
# Categorical columns where NA means "the house does not have this feature".
ABSENT_CAT = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "PoolQC", "Fence", "MiscFeature", "MasVnrType",
]
# Numeric columns where NA means zero (no basement / garage / veneer).
ABSENT_NUM = [
    "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "GarageCars", "GarageArea",
]

QUAL = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
ORDINAL_MAPS = {
    **{c: QUAL for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                         "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]},
    "BsmtExposure": {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0},
    "BsmtFinType1": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "BsmtFinType2": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "GarageFinish": {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0},
    "Functional": {"Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4, "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0},
    "LotShape": {"Reg": 3, "IR1": 2, "IR2": 1, "IR3": 0},
    "LandSlope": {"Gtl": 2, "Mod": 1, "Sev": 0},
    "PavedDrive": {"Y": 2, "P": 1, "N": 0},
    "CentralAir": {"Y": 1, "N": 0},
}

# Dropped: identifiers, a near-constant column, and GarageYrBlt (r≈0.84 with YearBuilt
# and undefined when there's no garage).
DROP = ["Order", "PID", "Utilities", "GarageYrBlt"]

# Feature groups used for the ablation study (Analysis A).
FEATURE_GROUPS = {
    "Size": ["GrLivArea", "TotalSF", "1stFlrSF", "2ndFlrSF", "TotalBsmtSF", "LotArea",
             "LotFrontage", "GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2",
             "BsmtUnfSF", "MasVnrArea", "LowQualFinSF", "TotRmsAbvGrd", "BedroomAbvGr",
             "KitchenAbvGr", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch",
             "ScreenPorch", "PoolArea", "TotalPorchSF", "QualxArea"],
    "Quality": ["OverallQual", "OverallCond", "ExterQual", "ExterCond", "BsmtQual",
                "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "HeatingQC",
                "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
                "Functional", "GarageFinish"],
    "Age": ["YearBuilt", "YearRemodAdd", "HouseAge", "RemodAge", "IsRemodeled",
            "YrSold", "MoSold"],
    "Location": ["Neighborhood", "MSZoning", "Condition1", "Condition2", "LotConfig",
                 "LandContour", "LandSlope", "LotShape", "Street", "Alley"],
    "Amenities": ["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath", "TotalBath",
                  "Fireplaces", "GarageType", "CentralAir", "Heating", "Electrical",
                  "PavedDrive", "Fence", "MiscFeature", "MiscVal", "HasGarage",
                  "HasBsmt", "HasFireplace", "HasPool", "Has2ndFlr"],
    "Building": ["MSSubClass", "BldgType", "HouseStyle", "RoofStyle", "RoofMatl",
                 "Exterior1st", "Exterior2nd", "MasVnrType", "Foundation"],
    "Sale": ["SaleType", "SaleCondition"],
}


# ---------------------------------------------------------------- loading
def _clean_name(c: str) -> str:
    return c.replace(" ", "").replace("/", "")


def load_raw() -> pd.DataFrame:
    """Load the CSV with tidy column names ('Gr Liv Area' -> 'GrLivArea')."""
    df = pd.read_csv(RAW_CSV, index_col=0)
    df.columns = [_clean_name(c) for c in df.columns]
    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """De Cock (2011) recommends removing houses over 4,000 sq ft of living area."""
    return df[df["GrLivArea"] <= 4000].reset_index(drop=True)


def fill_absent(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ABSENT_CAT:
        if c in df:
            df[c] = df[c].fillna("None")
    for c in ABSENT_NUM:
        if c in df:
            df[c] = df[c].fillna(0)
    return df


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cleaning + feature engineering. No learned statistics, so no leakage."""
    df = fill_absent(df.drop(columns=[c for c in DROP + [TARGET] if c in df], errors="ignore"))

    # CSV columns with blanks and UI defaults can represent class 50 as 50.0.
    df["MSSubClass"] = df["MSSubClass"].astype("str").str.replace(r"\.0+$", "", regex=True)
    for col, mapping in ORDINAL_MAPS.items():
        df[col] = df[col].map(mapping).astype(float)  # unknown level -> NaN -> imputed

    # Engineered features
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
    df["RemodAge"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
    df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                       + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
    df["TotalPorchSF"] = df[["WoodDeckSF", "OpenPorchSF", "EnclosedPorch",
                             "3SsnPorch", "ScreenPorch"]].sum(axis=1)
    df["QualxArea"] = df["OverallQual"] * df["GrLivArea"]
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["Has2ndFlr"] = (df["2ndFlrSF"] > 0).astype(int)
    return df


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    return num, cat


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                  min_frequency=10, sparse_output=False))])
    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def get_data():
    """Return X_train, X_test, y_train, y_test (y = log1p(SalePrice)) and the raw frame."""
    raw = remove_outliers(load_raw())
    X = featurize(raw)
    y = np.log1p(raw[TARGET])
    strata = pd.qcut(raw[TARGET], 5, labels=False)  # keep the price mix the same in both
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strata)
    return X_tr, X_te, y_tr, y_te, raw


def ui_defaults(raw_train: pd.DataFrame) -> dict:
    """Median/mode of every raw input column, used to pre-fill the UI form."""
    df = fill_absent(raw_train.drop(columns=[c for c in DROP + [TARGET] if c in raw_train]))
    out = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            out[c] = float(df[c].median())
        else:
            out[c] = str(df[c].mode().iloc[0])
    return out
