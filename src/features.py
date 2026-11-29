"""Feature definitions, leakage audit, chronological split and the sklearn preprocessor.

Everything that LEARNS statistics (imputation, scaling, one-hot vocabulary, PCA) lives in
an sklearn Pipeline, so it is fit on the training period only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DATASET, TRAIN_END, VAL_END

TARGET = "logp"            # log(sale price); metrics are reported in dollars too

# ------------------------------------------------------------------ feature groups
FEATURE_GROUPS: dict[str, list[str]] = {
    "Property": ["class_name", "ptype", "tax_class_at_time_of_sale", "residential_units",
                 "commercial_units", "total_units", "land_square_feet", "gross_square_feet",
                 "sqft_per_unit", "gross_sqft_missing", "year_built", "building_age",
                 "years_since_alteration", "was_altered", "unit_floor", "unit_floor_share",
                 "is_penthouse"],
    "Building & lot (PLUTO)": ["p_lotarea", "p_bldgarea", "p_resarea", "p_comarea", "p_numbldgs",
                               "p_numfloors", "p_unitsres", "p_unitstotal", "p_lotfront",
                               "p_lotdepth", "p_bldgfront", "p_bldgdepth", "p_builtfar",
                               "p_residfar", "p_commfar", "p_facilfar", "lot_coverage",
                               "far_utilisation", "bldg_avg_unit_sqft", "res_share_of_bldg",
                               "mixed_use", "in_historic_district", "is_landmark",
                               "zoning_family", "bldgclass_letter", "p_landuse",
                               "p_proxcode", "p_irrlotcode", "p_lottype", "p_bsmtcode"],
    "Location": ["borough_name", "latitude", "longitude", "dist_subway_m", "subway_within_800m",
                 "dist_midtown_km", "dist_downtown_km", "bearing_from_midtown"],
    "Neighbourhood (ACS + crime)": ["acs_population", "acs_median_age", "acs_median_income",
                                    "acs_median_home_value", "acs_median_rent", "acs_owner_share",
                                    "acs_vacancy_rate", "acs_bachelor_plus", "acs_poverty_rate",
                                    "acs_unemployment", "acs_median_year_built",
                                    "acs_long_commute_share", "acs_pop_per_lot_area",
                                    "log_crime_prev_year"],
    "Market level (past sales)": ["lvl_boro_logprice", "lvl_nbhd_logprice", "lvl_nbhd_count",
                                  "lvl_zip_logprice", "lvl_zip_count", "nbhd_house_logppsf",
                                  "bldg_logprice", "bldg_prior_sales", "bldg_vs_nbhd"],
    "Repeat sale": ["prev_sale_logprice", "years_since_prev_sale", "n_prior_sales",
                    "is_repeat_sale"],
    "Macro & calendar": ["macro_mortgage30us", "macro_mortgage_change_12m", "macro_cpiaucsl",
                         "macro_cpiaucsl_yoy", "macro_nyur", "macro_nyxrsa", "macro_nyxrsa_yoy",
                         "macro_fedfunds", "sale_year", "sale_month", "sale_quarter",
                         "months_since_2016", "covid_period"],
}
FEATURES = [c for g in FEATURE_GROUPS.values() for c in g]
CATEGORICAL = ["class_name", "ptype", "tax_class_at_time_of_sale", "borough_name",
               "zoning_family", "bldgclass_letter", "p_landuse", "p_proxcode",
               "p_irrlotcode", "p_lottype", "p_bsmtcode"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
GROUP_OF = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}

# Core features for the simple OLS baseline the brief asks for
OLS_CORE = ["gross_square_feet", "residential_units", "building_age", "dist_midtown_km",
            "acs_median_income"]

# ------------------------------------------------------------------ leakage audit
LEAKAGE_AUDIT = [
    ("Sale price, price per sq ft", "EXCLUDED", "The target itself / computed from it."),
    ("Assessed values (assessland, assesstot, exempttot)", "EXCLUDED",
     "Current PLUTO assessments are set AFTER many of the sales and partly from them. Never downloaded."),
    ("Building class / tax class 'as of final roll'", "EXCLUDED",
     "Recorded on the latest roll, after the sale. We use the 'at time of sale' versions."),
    ("Address, apartment, BBL, block, lot", "EXCLUDED",
     "Identifiers: would let a model memorise repeat sales instead of learning value."),
    ("Raw neighbourhood / zip as target encoding", "REPLACED",
     "Replaced by trailing 12-month price levels from strictly earlier months of the training period, shrunk to the borough level."),
    ("Previous sale of the same unit", "SAFE (time-aware)",
     "A public deed known before the sale. Only training-period sales are used, so test labels never leak."),
    ("Building price level (same BBL)", "SAFE (time-aware)",
     "Mean price of earlier sales in the same building: training period only, strictly earlier days, never the unit's own sale."),
    ("Apartment floor (from unit number)", "SAFE", "Parsed from the unit label on the deed, known before the sale."),
    ("PLUTO building & lot attributes", "SAFE with fix",
     "PLUTO is a 2025 snapshot. Alteration years after the sale are zeroed, and building fields are blanked if the lot was rebuilt after the sale."),
    ("ACS 2017-21 tract demographics", "SAFE (slow-moving)",
     "Published Dec 2022, before the test period. For 2016-21 training rows they are a slowly changing structural attribute, a documented limitation."),
    ("NYPD crime counts", "SAFE (lagged)", "Previous calendar year's complaints in the precinct."),
    ("FRED macro series", "SAFE (lagged)",
     "Shifted by the publication delay: mortgage 1 month, CPI and unemployment 2 months, Case-Shiller 3 months."),
    ("Listing price, days on market", "NOT AVAILABLE", "Not in registry data, so no risk."),
    ("Subway distances, distance to the centre", "SAFE", "Static geography."),
]


# ------------------------------------------------------------------ data access
def load_dataset(columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(DATASET, columns=columns)
    for c in CATEGORICAL:
        if c in df:
            df[c] = df[c].astype(str).replace({"nan": "NA", "None": "NA", "<NA>": "NA"})
    return df


def period_of(dates: pd.Series) -> pd.Series:
    m = dates.dt.to_period("M")
    return pd.Series(np.select([m <= pd.Period(TRAIN_END, "M"), m <= pd.Period(VAL_END, "M")],
                               ["train", "val"], "test"), index=dates.index)


def split(df: pd.DataFrame):
    """Chronological split: train 2016-2022, validation 2023, test 2024-2025."""
    p = period_of(df["sale_date"])
    return df[p == "train"], df[p == "val"], df[p == "test"]


def build_preprocessor(num_cols=None, cat_cols=None, scale=True, num_impute="median",
                       add_indicator=True) -> ColumnTransformer:
    num_cols = NUMERIC if num_cols is None else num_cols
    cat_cols = CATEGORICAL if cat_cols is None else cat_cols
    num_steps = [("impute", SimpleImputer(strategy=num_impute, add_indicator=add_indicator,
                                          keep_empty_features=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="NA")),
                         ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                  min_frequency=200, sparse_output=False,
                                                  dtype=np.float32))])
    t = []
    if num_cols:
        t.append(("num", Pipeline(num_steps), list(num_cols)))
    if cat_cols:
        t.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(t, verbose_feature_names_out=False)
