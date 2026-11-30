"""Verify Phase 05 evidence and public recording provenance before baseline work."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase03_clean import digest
from src.phase05_historical_encoding import EVIDENCE
from src.phase05_study import REPORTS, SPLITS, development
from src.phase04_verify import verify


def run():
    X, y, _, _, folds = development()
    split = verify(SPLITS)
    anchor = json.loads(Path("reports/phase04/deterministic_verification.json").read_text(encoding="utf-8"))
    config_path = Path("configs/phase05_preprocessing.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if split["sha256"] != anchor["sha256"] or config["split_sha256"] not in split["sha256"].values():
        raise ValueError("Frozen cohort hash mismatch")
    counts = split["primary_role_counts"]
    if sum(counts.values()) != 101049 or counts["train"] + counts["validation"] != 73299:
        raise ValueError("Frozen active cohort changed")
    if len(X) != 77935 or len(X.columns) != 59 or not X.index.equals(y.index):
        raise ValueError("Unexpected development cohort")
    names = {"imputation_comparison": 70, "encoding_comparison": 70,
             "target_comparison": 30, "historical_target_encoding": 10,
             "supplemental_comparison": 19}
    expected = folds[folds.scheme.eq("expanding_primary") & folds.assignment.eq("validation")].groupby("fold").size()
    for name, row_count in names.items():
        frame = pd.read_csv(REPORTS/f"{name}.csv")
        if len(frame) != row_count or not frame.rows.eq(frame.fold.astype(str).map(expected)).all():
            raise ValueError(f"Incomplete or misaligned scores: {name}")
        if not np.isfinite(frame[["rmsle", "rmse", "mae", "bias"]]).all().all():
            raise ValueError(f"Nonfinite metrics: {name}")
    ref = pd.read_parquet(EVIDENCE)
    proof = json.loads((REPORTS/"acris_evidence.json").read_text(encoding="utf-8"))
    population = pd.read_parquet(SPLITS/"manifest.parquet", columns=["transaction_id", "role", "purge_reason", "sale_date"])
    eligible = population[population.role.eq("train") & population.purge_reason.eq("")].set_index("transaction_id")
    if not (len(ref) and len(ref) == proof["matched_training_ids"] and ref.transaction_id.is_unique
            and digest(EVIDENCE) == proof["sha256"] and not proof["protected_targets_opened"]
            and ref.transaction_id.isin(eligible.index).all() and ref.available_at.gt(ref.recorded).all()
            and ref.available_at.gt(ref.modified).all()):
        raise ValueError("Invalid public recording provenance")
    if not ref.available_at.gt(ref.transaction_id.map(eligible.sale_date)).all():
        raise ValueError("Availability precedes the recorded sale")
    output = REPORTS/"verification.json"
    hashes = {file.name: digest(file) for file in sorted(REPORTS.iterdir()) if file.is_file() and file != output}
    record = {"dataset_split_verification": split, "development_source_rows": len(X), "active_development_rows": 73299, "feature_count": X.shape[1],
              "completed_fold_trials": names, "preprocessing_config_sha256": digest(config_path),
              "protected_targets_opened": False, "report_sha256": hashes}
    output.write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    run()
