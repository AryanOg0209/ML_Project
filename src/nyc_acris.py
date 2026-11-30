"""Acquire conservative public-record evidence for NYC training reference prices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import pandas as pd
import requests

from src.phase03_clean import development_labels, digest
from src.phase05_study import SPLITS
from src.phase04_verify import verify

CACHE = Path("data/raw/nyc/acris_phase05")
MASTER = "https://data.cityofnewyork.us/resource/bnx9-e6tj.json"
LEGALS = "https://data.cityofnewyork.us/resource/8h5j-fqxa.json"
CUTOFF = pd.Timestamp("2022-01-01")


def fetch(url, params):
    fingerprint = sha256(json.dumps([url,params],sort_keys=True).encode()).hexdigest()
    path = CACHE / f"{fingerprint}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=(15,35))
            response.raise_for_status()
            values = response.json()
            if not isinstance(values,list):
                raise ValueError("Unexpected ACRIS response")
            temporary = path.with_suffix(".part")
            temporary.write_text(json.dumps(values),encoding="utf-8")
            temporary.replace(path)
            return values
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def master(year):
    filters = (f"doc_type='DEED' AND document_date>='{year}-01-01T00:00:00' "
               f"AND document_date<'{year+1}-01-01T00:00:00' AND document_amt>=10000 "
               "AND recorded_datetime<'2022-01-01T00:00:00' AND modified_date<'2022-01-01T00:00:00'")
    entries = []
    for offset in range(0,250000,10000):
        page = fetch(MASTER,{"$select":"document_id,document_date,document_amt,recorded_datetime,modified_date,percent_trans",
                             "$where":filters,"$order":"document_id","$limit":10000,"$offset":offset})
        entries.extend(page)
        if len(page)<10000:
            return entries
    raise ValueError("ACRIS master pagination limit reached")


def legal_batch(ids):
    quoted = ",".join("'" + key + "'" for key in ids)
    result = fetch(LEGALS,{"$select":"document_id,borough,block,lot,partial_lot",
                         "$where":f"document_id IN ({quoted})","$limit":20000})
    if len(result)>=20000:
        raise ValueError("Incomplete ACRIS legal batch")
    return result


def resolve(sales, deeds, legals):
    records = deeds.merge(legals,on="document_id",validate="one_to_one")
    records["available_at"] = records[["recorded","modified"]].max(axis=1).dt.normalize()+pd.Timedelta(days=1)
    candidates = sales.merge(records,on=["bbl","sale_date","sale_price"],validate="many_to_many")
    candidates = candidates[candidates.recorded.ge(candidates.sale_date)&candidates.available_at.lt(CUTOFF)]
    candidates = candidates[~candidates.transaction_id.duplicated(keep=False)]
    return candidates[["transaction_id","available_at","document_id","recorded","modified"]].sort_values("transaction_id")


def run(out, report_path=Path("reports/phase05/acris_evidence.json")):
    CACHE.mkdir(parents=True,exist_ok=True)
    verify(SPLITS)
    population = pd.read_parquet(SPLITS/"manifest.parquet",columns=["transaction_id","role","purge_reason"])
    ids = population.loc[population.role.eq("train") & population.purge_reason.eq(""),"transaction_id"]
    sales = development_labels().set_index("transaction_id").loc[ids].reset_index()
    sales = sales[sales.bbl.str.startswith(("1","2","3","4"))][["transaction_id","bbl","sale_date","sale_price"]]
    sales["sale_date"] = pd.to_datetime(sales.sale_date)
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows = [row for year in executor.map(master,(2019,2020,2021)) for row in year]
    print("Master deed rows",len(rows),flush=True)
    deeds = pd.DataFrame(rows).drop_duplicates()
    duplicated = deeds.document_id.duplicated(keep=False)
    ambiguous = int(deeds.loc[duplicated,"document_id"].nunique())
    deeds = deeds[~duplicated]
    print("Ambiguous ACRIS master document IDs excluded:",ambiguous,flush=True)
    deeds = deeds[pd.to_numeric(deeds.percent_trans,errors="coerce").eq(100)].copy()
    for original, field in (("document_date","sale_date"),("recorded_datetime","recorded"),("modified_date","modified")):
        deeds[field] = pd.to_datetime(deeds[original],errors="coerce").dt.normalize()
    deeds["sale_price"] = pd.to_numeric(deeds.document_amt,errors="coerce").astype(float)
    deeds = deeds.dropna(subset=["sale_date","recorded","modified","sale_price"])
    deeds = deeds.merge(sales[["sale_date","sale_price"]].drop_duplicates(),on=["sale_date","sale_price"])
    ids_to_fetch = sorted(deeds.document_id.unique())
    print("Deeds with an exact training sale date and amount",len(ids_to_fetch),flush=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows = [row for batch in executor.map(legal_batch,
                (ids_to_fetch[i:i+125] for i in range(0,len(ids_to_fetch),125))) for row in batch]
    parcels = pd.DataFrame(rows).drop_duplicates()
    parcels = parcels[~parcels.document_id.duplicated(keep=False)].copy()
    parcels = parcels[parcels.partial_lot.eq("E")]
    parcels["bbl"] = parcels.borough + parcels.block.str.zfill(5) + parcels.lot.str.zfill(4)
    evidence = resolve(sales,deeds,parcels[["document_id","bbl"]])
    out.parent.mkdir(parents=True,exist_ok=True)
    temp = out.with_suffix(".tmp")
    evidence.to_parquet(temp,index=False)
    temp.replace(out)
    report = {"source":"NYC ACRIS master and legals","master":MASTER,"legals":LEGALS,
              "date_bound":"Midnight after the later of recorded and modified. Full single-parcel DEED only.",
              "matched_training_ids":len(evidence),"candidate_training_ids_four_boroughs":len(sales),
              "ambiguous_master_document_ids_excluded":ambiguous,
              "sha256":digest(out),"protected_targets_opened":False}
    report_path.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("data/processed/nyc/acris/reference.parquet"))
    parser.add_argument("--report",type=Path,default=Path("reports/phase05/acris_evidence.json"))
    args = parser.parse_args()
    run(args.output, args.report)
