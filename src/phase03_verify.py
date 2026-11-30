"""Verify Phase 03 partitions, hashes and reconciliation without protected labels."""
import argparse
import json
from pathlib import Path

import pandas as pd
from pyarrow.parquet import read_schema

from src.phase03_clean import FEATURE_ID, ROLE, assert_frozen, check_gates, digest


def verify(path):
    expected = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    policy = assert_frozen(path / "frozen_policy.json", expected["policy_sha256"])
    schema = pd.read_csv(path / "canonical_schema.csv")
    required_columns = [FEATURE_ID, *policy["selected_features"]]
    if schema.loc[schema.role.eq("model_feature"), "feature"].tolist() != required_columns[1:]:
        raise ValueError("Schema and policy feature lists differ")
    tally = pd.read_csv(path / "sequential_waterfall.csv")
    if not (tally.previous - tally.excluded).eq(tally.surviving).all():
        raise ValueError("Unreconciled waterfall")
    records = pd.read_csv(path / "partition_manifest.csv")
    observed = {}
    signatures = {}
    identities = set()
    for row in records.itertuples():
        if ROLE.get(row.year) != row.role:
            raise ValueError("Role and year mismatch")
        name = Path(row.path)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Invalid partition path")
        if row.kind == "features":
            if name != Path(row.role) / f"{row.year}_features.parquet":
                raise PermissionError("Unexpected feature partition path")
            if read_schema(path / name).names != required_columns:
                raise ValueError("Feature matrix contains unapproved columns")
            data = pd.read_parquet(path / name, columns=required_columns)
            if data.columns.tolist() != required_columns:
                raise ValueError("Feature matrix contains unapproved columns")
            ids = set(data[FEATURE_ID])
            if data[FEATURE_ID].isna().any() or ids & identities or len(ids) != len(data):
                raise ValueError("Partition identities are missing or duplicated")
            identities.update(ids)
            observed[row.year] = len(data)
            if int(tally[tally.year.eq(row.year)].iloc[-1].surviving) != len(data):
                raise ValueError("Persisted features and waterfall disagree")
        elif row.kind == "development targets" and row.role in ("train", "validation"):
            if name != Path(row.role) / f"{row.year}_targets.parquet":
                raise PermissionError("Unexpected development target path")
            if read_schema(path / name).names != [FEATURE_ID, "sale_price"]:
                raise ValueError("Invalid development target schema")
            data = pd.read_parquet(path / name, columns=[FEATURE_ID, "sale_price"])
            feature_ids = pd.read_parquet(path / row.role / f"{row.year}_features.parquet",
                                          columns=[FEATURE_ID])[FEATURE_ID]
            if (data.columns.tolist() != [FEATURE_ID, "sale_price"] or
                not data.sale_price.ge(policy["rules"]["minimum_price_usd"]).all() or
                not data[FEATURE_ID].equals(feature_ids)):
                raise ValueError("Invalid or unmatched development labels")
        else:
            raise PermissionError("Unexpected artifact or attempted protected target access")
        if len(data) != row.rows or digest(path / name) != row.sha256:
            raise ValueError("Persisted artifact failed checksum or row count")
        signatures[row.path] = row.sha256
    if set(observed) != set(ROLE) or sum(observed.values()) != expected["records"]:
        raise ValueError("Dataset counts do not match summary")
    return {"records_by_year": observed, "records": sum(observed.values()), "features": len(required_columns)-1,
            **check_gates(sum(observed.values()), len(required_columns)-1, policy["rules"]),
            "sha256": signatures, "policy_sha256": expected["policy_sha256"],
            "protected_targets_opened": False}


def run(path, repeat=None):
    first = verify(path)
    if repeat is not None:
        second = verify(repeat)
        if first != second:
            raise ValueError("Independent Phase 03 outputs differ")
        first["deterministic_partitions"] = True
    return first


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeat", type=Path)
    options = parser.parse_args()
    print(json.dumps(run(options.run, options.repeat), indent=2))
