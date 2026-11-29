"""Build the modelling table: NYC residential sales + PLUTO + ACS + subway + crime + FRED.

Setting: a HEDONIC VALUATION model at the moment of sale. Every feature must be known on
the sale date. Target-derived features (neighbourhood price levels, previous sale of the
same unit) only use sales from STRICTLY EARLIER MONTHS that fall in the TRAINING PERIOD
(<= TRAIN_END), so validation and test labels never feed any feature.

Steps
  1. Load sales, keep single-property residential classes, normalise types.
  2. Faulty-record handling (documented in reports/cleaning_log.csv):
       exact duplicates, non-market transfers (< $10k), bulk / portfolio sales,
       same-unit same-day repeats, implausible areas & years (set to NaN, not deleted),
       mis-geocoded points (outside NYC bounding box -> NaN, refilled from PLUTO).
  3. PLUTO join on BBL; condo unit lots fall back to the nearest lot on the same block.
  4. ACS 2017-21 tract demographics, subway distances, prior-year precinct crime,
     publication-lagged FRED macro series, calendar features.
  5. Time-aware target-derived features (neighbourhood price level, previous sale),
     plus a post-hoc relative-price check for non-market sales.

Run: python -m src.build_dataset
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.config import DATASET, NYC_RAW, PROCESSED, REPORTS_DIR, TRAIN_END

RES_CLASSES = {
    "01": "1-family", "02": "2-family", "03": "3-family", "04": "Class-1 condo",
    "09": "Co-op walkup", "10": "Co-op elevator", "12": "Condo walkup",
    "13": "Condo elevator", "15": "Condo 2-10 unit", "17": "Condo co-op",
}
PTYPE = {"01": "House", "02": "House", "03": "House", "04": "Condo", "09": "Co-op",
         "10": "Co-op", "12": "Condo", "13": "Condo", "15": "Condo", "17": "Condo"}
BORO = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"}
COUNTY_FIPS = {1: "061", 2: "005", 3: "047", 4: "081", 5: "085"}
MIDTOWN = (40.7549, -73.9840)   # Grand Central / Bryant Park
DOWNTOWN = (40.7069, -74.0113)  # Wall Street
NYC_BOX = (40.49, 40.92, -74.27, -73.68)
EARTH_M = 6_371_000

LOG: list[dict] = []


def log(step: str, before: int, after: int, note: str = "") -> None:
    LOG.append({"step": step, "rows_before": before, "rows_after": after,
                "removed": before - after, "note": note})
    print(f"  {step:45s} {before:>9,} -> {after:>9,}  {note}")


# ---------------------------------------------------------------- sales
def load_sales() -> pd.DataFrame:
    s = pd.read_csv(NYC_RAW / "sales.csv", dtype=str)
    n0 = len(s)
    s["cls"] = s["building_class_category"].str.strip().str[:2]
    s = s[s["cls"].isin(RES_CLASSES)].copy()
    log("keep single-property residential classes", n0, len(s), ", ".join(RES_CLASSES))

    num = ["borough", "block", "lot", "residential_units", "commercial_units", "total_units",
           "land_square_feet", "gross_square_feet", "year_built", "sale_price", "latitude",
           "longitude", "census_tract_2020", "community_board", "council_district", "zip_code"]
    for c in num:
        s[c] = pd.to_numeric(s[c].str.replace(",", ""), errors="coerce")
    s["sale_date"] = pd.to_datetime(s["sale_date"].str[:10])
    # Neighbourhood names repeat across boroughs (e.g. SUNNYSIDE in Queens and Staten Island)
    s["neighborhood"] = s["borough"].map(BORO) + ": " + s["neighborhood"].fillna("UNKNOWN").str.strip().str.title()
    s["bbl"] = pd.to_numeric(s["bbl"], errors="coerce")
    miss = s["bbl"].isna()
    s.loc[miss, "bbl"] = s["borough"] * 1e9 + s["block"] * 1e4 + s["lot"]
    s["bbl"] = s["bbl"].astype("int64")
    s["apartment_number"] = s["apartment_number"].fillna("").str.strip().str.upper()
    s["address"] = s["address"].fillna("").str.strip().str.upper()
    # A co-op's unit lives in the address ("..., 6D") rather than its own BBL.
    apt_from_addr = s["address"].str.extract(r",\s*([^,]+)$")[0].fillna("")
    s["unit"] = np.where(s["apartment_number"] != "", s["apartment_number"], apt_from_addr)
    s["unit_key"] = s["bbl"].astype(str) + "|" + s["unit"]
    return s


def clean_sales(s: pd.DataFrame) -> pd.DataFrame:
    n = len(s); s = s.drop_duplicates(subset=[c for c in s.columns if c != "cls"])
    log("exact duplicate rows", n, len(s))

    n = len(s); s = s[s["sale_price"] >= 10_000]
    log("non-market transfers (price < $10k)", n, len(s), "$0 deeds, family transfers")

    # Bulk / portfolio sales: one deed price repeated over several units/lots of a block.
    key = ["borough", "block", "sale_date", "sale_price"]
    grp = s.groupby(key)["unit_key"].transform("nunique")
    n = len(s); s = s[grp == 1]
    log("bulk / portfolio sales (shared deed price)", n, len(s),
        "same block, date and price on >1 unit")

    # Portfolio deeds spread over several blocks: same borough, date and an exact price that is
    # either non-round or large (two genuine $500,000 sales on one day must not be removed).
    distinctive = (s["sale_price"] % 1000 != 0) | (s["sale_price"] >= 5_000_000)
    grp = s.groupby(["borough", "sale_date", "sale_price"])["unit_key"].transform("nunique")
    n = len(s); s = s[~(distinctive & (grp > 1))]
    log("portfolio sales across blocks", n, len(s), "non-round or >= $5M price shared by >1 unit")

    n = len(s); s = s.sort_values("sale_date").drop_duplicates(["unit_key", "sale_date"], keep="last")
    log("same unit sold twice on the same day", n, len(s))

    # Implausible values -> missing (the row itself is kept).
    is_house = s["cls"].isin(["01", "02", "03"])
    for col, lo, hi in [("gross_square_feet", 300, 20_000), ("land_square_feet", 400, 200_000)]:
        bad = s[col].notna() & ((s[col] < lo) | (s[col] > hi))
        s.loc[s[col] == 0, col] = np.nan  # 0 = not recorded (normal for co-ops / condos)
        s.loc[bad & is_house, col] = np.nan
        s.loc[~is_house, col] = np.nan     # unit-level areas are not recorded for apartments
    s.loc[(s["year_built"] < 1800) | (s["year_built"] > s["sale_date"].dt.year + 1), "year_built"] = np.nan
    lat, lon = s["latitude"], s["longitude"]
    off = ~(lat.between(NYC_BOX[0], NYC_BOX[1]) & lon.between(NYC_BOX[2], NYC_BOX[3]))
    s.loc[off, ["latitude", "longitude"]] = np.nan
    print(f"  coordinates missing / outside NYC -> NaN: {int(off.sum()):,}")
    return s.reset_index(drop=True)


# ---------------------------------------------------------------- PLUTO
def join_pluto(s: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_csv(NYC_RAW / "pluto.csv", low_memory=False)
    p = p.dropna(subset=["bbl"]).copy()
    p["bbl"] = p["bbl"].astype("int64")
    p = p.drop_duplicates("bbl")
    p = p.drop(columns=["borough", "block", "lot"]).add_prefix("p_").rename(columns={"p_bbl": "bbl"})

    m = s.merge(p, on="bbl", how="left")
    m["pluto_match"] = np.where(m["p_latitude"].notna() | m["p_bldgclass"].notna(), "exact", "none")

    # Condo units carry unit lots (1001+) that PLUTO stores as one billing lot (75xx) on the
    # same block. Match them to the nearest PLUTO lot on the same block.
    todo = m.index[m["pluto_match"] == "none"]
    pb = p.assign(boro=p["bbl"] // 1_000_000_000, block=(p["bbl"] // 10_000) % 100_000)
    pb = pb.dropna(subset=["p_latitude"])
    blocks = pb.groupby(["boro", "block"])
    filled = 0
    for (b, blk), idx in m.loc[todo].groupby(["borough", "block"]).groups.items():
        try:
            cand = blocks.get_group((b, blk))
        except KeyError:
            continue
        rows = m.loc[idx]
        if rows["latitude"].notna().any() and len(cand) > 1:
            tree = BallTree(np.radians(cand[["p_latitude", "p_longitude"]].values), metric="haversine")
            q = rows[["latitude", "longitude"]].fillna(rows[["latitude", "longitude"]].mean())
            _, j = tree.query(np.radians(q.values), k=1)
            pick = cand.iloc[j[:, 0]]
        else:  # prefer the condo billing lot if present
            billing = cand[(cand["bbl"] % 10_000) >= 7501]
            pick = (billing if len(billing) else cand).iloc[[0] * len(rows)]
        cols = [c for c in p.columns if c != "bbl"]
        m.loc[idx, cols] = pick[cols].values
        m.loc[idx, "pluto_match"] = "same-block"
        filled += len(idx)
    print(f"  PLUTO: exact {int((m.pluto_match=='exact').sum()):,}, same-block {filled:,}, "
          f"unmatched {int((m.pluto_match=='none').sum()):,}")

    # PLUTO is a current snapshot. Information that post-dates the sale must not be used.
    yr = m["sale_date"].dt.year
    for c in ["p_yearalter1", "p_yearalter2"]:
        m.loc[m[c] > yr, c] = 0
    redeveloped = m["p_yearbuilt"] > yr + 1   # lot rebuilt after the sale
    bcols = ["p_bldgarea", "p_resarea", "p_comarea", "p_officearea", "p_retailarea",
             "p_garagearea", "p_numbldgs", "p_numfloors", "p_unitsres", "p_unitstotal",
             "p_bldgfront", "p_bldgdepth", "p_builtfar", "p_yearbuilt", "p_bsmtcode", "p_ext"]
    m.loc[redeveloped, bcols] = np.nan
    print(f"  PLUTO building fields blanked for lots rebuilt after the sale: {int(redeveloped.sum()):,}")
    m["latitude"] = m["latitude"].fillna(m["p_latitude"])
    m["longitude"] = m["longitude"].fillna(m["p_longitude"])
    return m


# ---------------------------------------------------------------- ACS
def read_acs(table: str) -> pd.DataFrame:
    d = pd.read_csv(NYC_RAW / f"acs_{table}.dat", sep="|", dtype=str)
    d = d[d["GEO_ID"].str.startswith("1400000US36")]
    d = d.set_index(d["GEO_ID"].str[-11:])
    est = [c for c in d.columns if "_E" in c]
    d = d[est].apply(pd.to_numeric, errors="coerce")
    return d.where(d >= 0)  # negative sentinels (-666666666 etc.) mean "not available"


def acs_features() -> pd.DataFrame:
    t = {k: read_acs(k) for k in ["b01003", "b01002", "b19013", "b25077", "b25064", "b25003",
                                  "b25002", "b15003", "b17001", "b23025", "b25035", "b08303"]}
    f = pd.DataFrame(index=t["b01003"].index)
    f["acs_population"] = t["b01003"]["B01003_E001"]
    f["acs_median_age"] = t["b01002"]["B01002_E001"]
    f["acs_median_income"] = t["b19013"]["B19013_E001"]
    f["acs_median_home_value"] = t["b25077"]["B25077_E001"]
    f["acs_median_rent"] = t["b25064"]["B25064_E001"]
    f["acs_owner_share"] = t["b25003"]["B25003_E002"] / t["b25003"]["B25003_E001"]
    f["acs_vacancy_rate"] = t["b25002"]["B25002_E003"] / t["b25002"]["B25002_E001"]
    e = t["b15003"]
    f["acs_bachelor_plus"] = e[[f"B15003_E0{i}" for i in range(22, 26)]].sum(axis=1) / e["B15003_E001"]
    f["acs_poverty_rate"] = t["b17001"]["B17001_E002"] / t["b17001"]["B17001_E001"]
    f["acs_unemployment"] = t["b23025"]["B23025_E005"] / t["b23025"]["B23025_E003"]
    f["acs_median_year_built"] = t["b25035"]["B25035_E001"]
    c = t["b08303"]
    f["acs_long_commute_share"] = c[["B08303_E011", "B08303_E012", "B08303_E013"]].sum(axis=1) / c["B08303_E001"]
    return f.replace([np.inf, -np.inf], np.nan)


def tract_geoid(m: pd.DataFrame, valid: pd.Index) -> pd.Series:
    """2020 tract GEOID. Primary: PLUTO bct2020 (1-digit borough + 6-digit tract, consistent).
    Fallback: the sales file's tract, which mixes formats ('336' = 336.00 but '31701' = 317.01),
    so both readings are tried and the one that exists in the ACS is kept."""
    county = m["borough"].map(COUNTY_FIPS)
    bct = m["p_bct2020"].map(lambda v: f"{int(v):07d}" if pd.notna(v) else None)
    prim = "36" + bct.str[0].map({"1": "061", "2": "005", "3": "047", "4": "081", "5": "085"}) + bct.str[1:]
    t = m["census_tract_2020"]
    as_whole = "36" + county + t.map(lambda v: f"{int(round(v * 100)):06d}" if pd.notna(v) else "")
    as_code = "36" + county + t.map(lambda v: f"{int(v):06d}" if pd.notna(v) else "")
    fb = as_whole.where(as_whole.isin(valid), as_code.where(as_code.isin(valid)))
    return prim.where(prim.isin(valid)).fillna(fb)


# ---------------------------------------------------------------- geography
def geo_features(m: pd.DataFrame) -> pd.DataFrame:
    sub = pd.read_csv(NYC_RAW / "subway.csv")
    st = np.radians(sub[["gtfs_latitude", "gtfs_longitude"]].dropna().values)
    tree = BallTree(st, metric="haversine")
    ok = m["latitude"].notna()
    pts = np.radians(m.loc[ok, ["latitude", "longitude"]].values)
    d, _ = tree.query(pts, k=1)
    m.loc[ok, "dist_subway_m"] = d[:, 0] * EARTH_M
    m.loc[ok, "subway_within_800m"] = tree.query_radius(pts, r=800 / EARTH_M, count_only=True)
    for name, (la, lo) in [("dist_midtown_km", MIDTOWN), ("dist_downtown_km", DOWNTOWN)]:
        m.loc[ok, name] = BallTree(np.radians([[la, lo]]), metric="haversine").query(pts, k=1)[0][:, 0] * EARTH_M / 1000
    m["bearing_from_midtown"] = np.degrees(np.arctan2(m["longitude"] - MIDTOWN[1], m["latitude"] - MIDTOWN[0]))
    return m


def crime_features(m: pd.DataFrame) -> pd.DataFrame:
    parts = [pd.read_csv(NYC_RAW / f) for f in ["crime_hist.csv", "crime_ytd.csv"]]
    c = pd.concat(parts).dropna()
    c = c.groupby(["addr_pct_cd", "yr"], as_index=False)["n"].max()
    c["key"] = c["addr_pct_cd"].astype(int).astype(str) + "|" + c["yr"].astype(int).astype(str)
    lut = c.set_index("key")["n"]
    prev = (m["sale_date"].dt.year - 1).astype(str)  # last full year = known at sale time
    key = m["p_policeprct"].map(lambda v: str(int(v)) if pd.notna(v) else "") + "|" + prev
    m["crime_prev_year"] = key.map(lut)
    return m


def macro_features(m: pd.DataFrame) -> pd.DataFrame:
    """Monthly macro values, shifted by their publication delay (months)."""
    lags = {"MORTGAGE30US": 1, "CPIAUCSL": 2, "NYUR": 2, "NYXRSA": 3, "FEDFUNDS": 1}
    month = m["sale_date"].dt.to_period("M")
    for sid, lag in lags.items():
        f = pd.read_csv(NYC_RAW / f"fred_{sid}.csv")
        f.columns = ["date", "v"]
        f["v"] = pd.to_numeric(f["v"], errors="coerce")
        s = f.assign(p=pd.to_datetime(f["date"]).dt.to_period("M")).groupby("p")["v"].mean().dropna()
        # carry the last published value forward: that is what a valuer would know on the day
        s = s.reindex(pd.period_range(s.index.min(), month.max(), freq="M")).ffill()
        shifted = s.copy(); shifted.index = shifted.index + lag   # value usable `lag` months later
        m[f"macro_{sid.lower()}"] = month.map(shifted)
        yoy = s.pct_change(12, fill_method=None); yoy.index = yoy.index + lag
        if sid in ("NYXRSA", "CPIAUCSL"):
            m[f"macro_{sid.lower()}_yoy"] = month.map(yoy)
        if sid == "MORTGAGE30US":
            d12 = s.diff(12); d12.index = d12.index + lag
            m["macro_mortgage_change_12m"] = month.map(d12)
    return m


# ---------------------------------------------------------------- engineered
def engineer(m: pd.DataFrame) -> pd.DataFrame:
    d = m["sale_date"]
    m["sale_year"] = d.dt.year
    m["sale_month"] = d.dt.month
    m["sale_quarter"] = d.dt.quarter
    m["sale_dow"] = d.dt.dayofweek
    m["months_since_2016"] = (d.dt.year - 2016) * 12 + d.dt.month - 1
    m["covid_period"] = ((d >= "2020-03-01") & (d < "2021-07-01")).astype(int)

    m["borough_name"] = m["borough"].map(BORO)
    m["class_name"] = m["cls"].map(RES_CLASSES)
    m["ptype"] = m["cls"].map(PTYPE)
    yb = m["year_built"].fillna(m["p_yearbuilt"].where(m["p_yearbuilt"] > 1800))
    m["year_built"] = yb
    m["building_age"] = (m["sale_year"] - yb).clip(lower=0)
    alter = m[["p_yearalter1", "p_yearalter2"]].max(axis=1).replace(0, np.nan)
    m["years_since_alteration"] = (m["sale_year"] - alter).clip(lower=0)
    m["was_altered"] = alter.notna().astype(int)
    m["lot_coverage"] = m["p_bldgarea"] / m["p_lotarea"].replace(0, np.nan)
    m["far_utilisation"] = m["p_builtfar"] / m["p_residfar"].replace(0, np.nan)
    m["bldg_avg_unit_sqft"] = m["p_resarea"] / m["p_unitsres"].replace(0, np.nan)
    m["res_share_of_bldg"] = m["p_resarea"] / m["p_bldgarea"].replace(0, np.nan)
    m["sqft_per_unit"] = m["gross_square_feet"] / m["residential_units"].replace(0, np.nan)
    m["mixed_use"] = (m["p_comarea"] > 0).astype(int)
    m["in_historic_district"] = m["p_histdist"].notna().astype(int)
    m["is_landmark"] = m["p_landmark"].notna().astype(int)
    m["zoning_family"] = m["p_zonedist1"].fillna("NA").str.extract(r"^([A-Z]+\d?)")[0].fillna("NA")
    m["bldgclass_letter"] = m["p_bldgclass"].fillna("NA").str[0]
    m["gross_sqft_missing"] = m["gross_square_feet"].isna().astype(int)
    m["log_crime_prev_year"] = np.log1p(m["crime_prev_year"])
    return m.replace([np.inf, -np.inf], np.nan)


def time_aware_targets(m: pd.DataFrame) -> pd.DataFrame:
    """Neighbourhood price levels and previous sale, using only strictly-earlier months that
    lie in the training period. For months after TRAIN_END the window is frozen at TRAIN_END."""
    m = m.sort_values("sale_date").reset_index(drop=True)
    m["logp"] = np.log(m["sale_price"])
    month = m["sale_date"].dt.to_period("M")
    end = pd.Period(TRAIN_END, "M")
    usable = month <= end
    m["ppsf_log"] = np.log(m["sale_price"] / m["gross_square_feet"])

    def rolling_level(keys: list[str], value: str, name: str, window=12, k=5):
        sub = m.loc[usable & m[value].notna()]
        g = sub.groupby(keys + [month[sub.index]])[value].agg(["sum", "count"])
        g.index = g.index.set_names(keys + ["mon"])
        g = g.reset_index()
        all_mon = pd.period_range(month.min(), month.max(), freq="M")
        out = []
        for key_vals, grp in g.groupby(keys):
            ser = grp.set_index("mon")[["sum", "count"]].reindex(all_mon, fill_value=0)
            ser.loc[ser.index > end] = 0       # never look at months after the training period
            roll = ser.rolling(window, min_periods=1).sum().shift(1)  # strictly earlier months
            # beyond TRAIN_END: freeze at the last fully-known window
            frozen = ser.loc[:end].rolling(window, min_periods=1).sum().iloc[-1]
            roll.loc[roll.index > end] = frozen.values
            roll = roll.reset_index().rename(columns={"index": "mon"})
            if not isinstance(key_vals, tuple):
                key_vals = (key_vals,)
            for kname, kv in zip(keys, key_vals):
                roll[kname] = kv
            out.append(roll)
        r = pd.concat(out)
        r[name + "_n"] = r["count"]
        r[name + "_sum"] = r["sum"]
        return r[keys + ["mon", name + "_n", name + "_sum"]]

    m["mon"] = month
    # level 1: borough x property type (prior for shrinkage), level 2: neighbourhood x type, level 3: zip
    for keys, name in [(["borough", "ptype"], "lvl_boro"), (["neighborhood", "ptype"], "lvl_nbhd"),
                       (["zip_code", "ptype"], "lvl_zip")]:
        m = m.merge(rolling_level(keys, "logp", name), on=keys + ["mon"], how="left")
    prior = m["lvl_boro_sum"] / m["lvl_boro_n"]
    for name, k in [("lvl_nbhd", 5), ("lvl_zip", 5)]:
        n = m[name + "_n"].fillna(0)
        m[f"{name}_logprice"] = (m[name + "_sum"].fillna(0) + k * prior) / (n + k)
        m[f"{name}_count"] = n
    m["lvl_boro_logprice"] = prior
    pps = rolling_level(["neighborhood"], "ppsf_log", "lvl_ppsf")
    m = m.merge(pps, on=["neighborhood", "mon"], how="left")
    m["nbhd_house_logppsf"] = m["lvl_ppsf_sum"] / m["lvl_ppsf_n"].replace(0, np.nan)
    m = m.drop(columns=[c for c in m.columns if c.endswith("_sum") or
                        (c.endswith("_n") and c.startswith("lvl_"))])

    # Previous sale of the same unit (repeat-sales information), training period only.
    m = m.sort_values("sale_date").reset_index(drop=True)
    in_train = m["mon"] <= end
    prev_p = m["logp"].where(in_train)
    prev_d = m["sale_date"].where(in_train)
    m["prev_sale_logprice"] = prev_p.groupby(m["unit_key"]).transform(lambda x: x.ffill().shift(1))
    last_d = prev_d.groupby(m["unit_key"]).transform(lambda x: x.ffill().shift(1))
    m["years_since_prev_sale"] = (m["sale_date"] - last_d).dt.days / 365.25
    m["n_prior_sales"] = in_train.astype(int).groupby(m["unit_key"]).transform(
        lambda x: x.cumsum().shift(1, fill_value=0))
    m["is_repeat_sale"] = m["prev_sale_logprice"].notna().astype(int)
    return m.drop(columns=["ppsf_log", "mon"])



def parse_floor(unit: str) -> float:
    """Floor from an apartment number: '12A' -> 12, '1203' -> 12, '3-F' -> 3, 'PH2' -> top.
    Returns NaN when the label carries no floor (e.g. '5', 'A', 'GARDEN')."""
    u = re.sub(r"(APT|UNIT|#|\.|\s)", "", str(unit).upper())
    if not u:
        return np.nan
    if u.startswith("PH"):
        return np.inf                       # penthouse: replaced by the building's top floor
    m = re.fullmatch(r"(\d{1,3})-?([A-Z]{1,2})", u)
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"(\d{3,4})", u)
    if m:
        return float(u[:-2])
    return np.nan


def unit_features(m: pd.DataFrame) -> pd.DataFrame:
    apt = m["ptype"] != "House"
    fl = m["unit"].where(apt, "").map(parse_floor)
    top = m["p_numfloors"]
    fl = fl.where(~np.isinf(fl), top)
    fl = fl.where((fl >= 0) & (fl <= top.fillna(120) + 1))
    m["unit_floor"] = fl
    m["unit_floor_share"] = fl / top.replace(0, np.nan)
    m["is_penthouse"] = (apt & m["unit"].fillna("").str.upper().str.replace(r"(APT|#|\s)", "", regex=True).str.startswith("PH")).astype(int)
    print(f"  unit floor parsed for {m.loc[apt, 'unit_floor'].notna().mean():.0%} of apartment sales")
    return m


def building_level(m: pd.DataFrame) -> pd.DataFrame:
    """Mean log price of EARLIER sales in the same building (BBL) and property type.
    Only training-period sales count, and only days strictly before the sale, so a unit never
    sees its own price, same-day sales or anything from the validation / test periods."""
    end = pd.Period(TRAIN_END, "M")
    in_train = m["sale_date"].dt.to_period("M") <= end
    day = (m.loc[in_train].groupby(["bbl", "ptype", "sale_date"])["logp"].agg(["sum", "count"])
           .groupby(level=[0, 1]).cumsum().reset_index())
    # cumulative up to and INCLUDING each day -> shift to "strictly before" via merge_asof
    day = day.sort_values("sale_date")
    q = m[["bbl", "ptype", "sale_date"]].reset_index().sort_values("sale_date")
    j = pd.merge_asof(q, day.rename(columns={"sale_date": "d"}), left_on="sale_date", right_on="d",
                      by=["bbl", "ptype"], allow_exact_matches=False, direction="backward")
    j = j.set_index("index").reindex(m.index)
    m["bldg_prior_sales"] = j["count"].fillna(0)
    m["bldg_logprice"] = j["sum"] / j["count"]
    m["bldg_vs_nbhd"] = m["bldg_logprice"] - m["lvl_nbhd_logprice"]
    apt = m["ptype"] != "House"
    print(f"  building price level available for {m.loc[apt & ~in_train, 'bldg_logprice'].notna().mean():.0%} of val/test apartment sales")
    return m


def flag_relative_outliers(m: pd.DataFrame) -> pd.DataFrame:
    """A sale at < 15% of its neighbourhood's prior price level is almost always a non-market
    transfer that slipped past the $10k floor (e.g. a $40k "sale" of a $900k house). The rule
    compares against PAST levels only, and we never cut the top tail (genuine luxury sales)."""
    rel = m["logp"] - m["lvl_nbhd_logprice"]
    bad = rel < np.log(0.15)
    n = len(m); m = m[~bad].copy()
    log("non-market: price < 15% of prior nbhd level", n, len(m), "luxury tail is NOT trimmed")

    # Whole-building deeds filed under an apartment class: no real unit label ("", COOP, RESI...)
    # and a price > 10x the neighbourhood level. Real penthouses carry a unit number and stay.
    u = m["unit"].fillna("").str.upper().str.strip()
    nonunit = (u == "") | u.str.fullmatch(r"(COOP|CO-OP|RESI|RES|RESIDENTIAL|BLDG|BUILDING|N/A|NA|ALL|-|\.)")
    rel = m["logp"] - m["lvl_nbhd_logprice"]
    bldg = (m["ptype"] != "House") & nonunit & (rel > np.log(10))
    n = len(m); m = m[~bldg].copy()
    log("whole-building deeds under apartment class", n, len(m), "no unit label and > 10x nbhd level")
    return m


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    print("Sales"); s = clean_sales(load_sales())
    print("PLUTO"); m = join_pluto(s)
    print("ACS"); acs = acs_features()
    m["tract_geoid"] = tract_geoid(m, acs.index)
    m = m.merge(acs, left_on="tract_geoid", right_index=True, how="left")
    lot_area = m.groupby("tract_geoid")["p_lotarea"].transform("median")
    m["acs_pop_per_lot_area"] = m["acs_population"] / lot_area
    print(f"  ACS matched: {m['acs_median_income'].notna().mean():.1%}")
    print("Geography"); m = geo_features(m)
    print("Crime"); m = crime_features(m)
    print("Macro"); m = macro_features(m)
    print("Engineer"); m = engineer(m)
    print("Time-aware price levels"); m = time_aware_targets(m)
    m = flag_relative_outliers(m)
    m = unit_features(m)
    m = building_level(m)
    m = m.drop(columns=["ease-ment", "building_class_at_present", "easement"], errors="ignore")
    m.to_parquet(DATASET, index=False)
    pd.DataFrame(LOG).to_csv(REPORTS_DIR / "cleaning_log.csv", index=False)
    print(f"\nSaved {DATASET.name}: {len(m):,} rows x {m.shape[1]} columns")
    print(m.groupby([m['sale_date'].dt.year, 'ptype']).size().unstack())


if __name__ == "__main__":
    main()
