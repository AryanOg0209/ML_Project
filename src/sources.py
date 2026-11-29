"""Download every raw data source used by the project into data/raw/nyc/.

All sources are public, official and keyless:

| File                    | Source (publisher)                                              | Licence / terms            |
|-------------------------|-----------------------------------------------------------------|----------------------------|
| sales.csv               | NYC Dept. of Finance - Citywide Annualized Calendar Sales       | NYC Open Data, public use  |
|                         | (Socrata w2pb-icbu), 2016-2025                                   |                            |
| pluto.csv               | NYC Dept. of City Planning - PLUTO tax-lot file (64uk-42ks)     | NYC Open Data, public use  |
| subway.csv              | MTA - Subway Stations (data.ny.gov 39hk-dx4f)                   | NY Open Data, public use   |
| crime_precinct_year.csv | NYPD Complaint Data Historic + Current YTD, counted per         | NYC Open Data, public use  |
|                         | precinct and report year (qgea-i56i, 5uac-w243)                  |                            |
| acs_<table>.dat         | US Census Bureau - ACS 2017-2021 5-year, table-based summary    | Public domain (US Gov.)    |
|                         | file, census tracts (2020 boundaries)                            |                            |
| fred_<series>.csv       | Federal Reserve Bank of St. Louis - FRED                        | Public; cite FRED          |

Run: python -m src.sources          (about 5-10 minutes, ~600 MB)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.config import NYC_RAW

SOCRATA = "https://data.cityofnewyork.us/resource"
ACS_BASE = "https://www2.census.gov/programs-surveys/acs/summary_file/2021/table-based-SF/data/5YRData"

# ACS tables (2020 tracts). Variable meanings are decoded in src/build_dataset.py.
ACS_TABLES = ["b01003", "b01002", "b19013", "b25077", "b25064", "b25003", "b25002",
              "b15003", "b17001", "b23025", "b25035", "b08303"]

# FRED series: (id, meaning, publication lag in months used when joining)
FRED_SERIES = {
    "MORTGAGE30US": "30-year fixed mortgage rate, weekly (Freddie Mac PMMS)",
    "CPIAUCSL": "US CPI, all urban consumers, monthly",
    "NYUR": "New York State unemployment rate, monthly",
    "NYXRSA": "S&P/Case-Shiller NY home price index, monthly",
    "FEDFUNDS": "Effective federal funds rate, monthly",
}

PLUTO_COLS = [
    "bbl", "borough", "block", "lot", "cd", "bct2020", "schooldist", "council", "zipcode",
    "policeprct", "zonedist1", "splitzone", "bldgclass", "landuse", "ownertype", "lotarea",
    "bldgarea", "comarea", "resarea", "officearea", "retailarea", "garagearea", "numbldgs",
    "numfloors", "unitsres", "unitstotal", "lotfront", "lotdepth", "bldgfront", "bldgdepth",
    "ext", "proxcode", "irrlotcode", "lottype", "bsmtcode", "yearbuilt", "yearalter1",
    "yearalter2", "histdist", "landmark", "builtfar", "residfar", "commfar", "facilfar",
    "latitude", "longitude", "condono",
]


def fetch(url: str, dest: Path, min_bytes: int = 1000) -> None:
    if dest.exists() and dest.stat().st_size > min_bytes:
        print(f"  cached  {dest.name}")
        return
    print(f"  fetch   {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-sSfL", "--retry", "3", "-m", "1800", "-o", str(tmp), url], check=True)
    tmp.rename(dest)


def main() -> None:
    NYC_RAW.mkdir(parents=True, exist_ok=True)
    print("NYC rolling sales (2016-2025)")
    fetch(f"{SOCRATA}/w2pb-icbu.csv?$limit=2000000&$order=:id", NYC_RAW / "sales.csv")

    print("PLUTO tax lots")
    fetch(f"{SOCRATA}/64uk-42ks.csv?$select={','.join(PLUTO_COLS)}&$limit=2000000&$order=:id",
          NYC_RAW / "pluto.csv")

    print("MTA subway stations")
    fetch("https://data.ny.gov/resource/39hk-dx4f.csv?$limit=5000", NYC_RAW / "subway.csv")

    print("NYPD complaints per precinct-year")
    q = "$select=addr_pct_cd,date_extract_y(rpt_dt) as yr,count(*) as n&$group=addr_pct_cd,yr&$limit=50000"
    fetch(f"{SOCRATA}/qgea-i56i.csv?{q}".replace(" ", "%20"), NYC_RAW / "crime_hist.csv", 100)
    fetch(f"{SOCRATA}/5uac-w243.csv?{q}".replace(" ", "%20"), NYC_RAW / "crime_ytd.csv", 100)

    print("Census ACS 2017-2021 5-year tables")
    for t in ACS_TABLES:
        fetch(f"{ACS_BASE}/acsdt5y2021-{t}.dat", NYC_RAW / f"acs_{t}.dat")

    print("FRED macro series")
    for s in FRED_SERIES:
        fetch(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", NYC_RAW / f"fred_{s}.csv", 100)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
