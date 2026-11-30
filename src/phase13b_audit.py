"""Phase 13B audit from saved aggregate outputs. Opens no row-level data or 2024 targets.

Run from the repository root: python -m src.phase13b_audit
"""
import json
from pathlib import Path

import pandas as pd

from src.phase03_clean import digest, policy_digest
from src.phase11_training import LOCK, canonical_digest, read
from src.portability import artifact_path, matches_digest

OUT = Path("reports/phase13b")


def external_files(lock):
    reference = lock["comparable_reference"]["path"]
    rows = [(reference, lock["artifacts"][reference], "All predictions: startup fails without it")]
    sealed = read(Path("reports/phase03/verification.json"))["sha256"]
    root = "data/processed/nyc/phase03/verified_v1"
    for year in range(2019, 2023):
        role = "train" if year < 2022 else "validation"
        for kind in ("features", "targets"):
            name = f"{role}/{year}_{kind}.parquet"
            rows.append((f"{root}/{name}", sealed[name], "Metadata, template and market views"))
    splits = read(Path("reports/phase04/verification.json"))["sha256"]
    rows.append(("data/splits/phase04/verified/manifest.parquet", splits["manifest.parquet"],
                 "Metadata, template and market views"))
    rows.append(("data/splits/phase04/verified/summary.json", splits.get("summary.json", "NOT RECORDED"),
                 "Phase 08 regression replay"))
    rows.append(("data/processed/nyc/integrated_sales.parquet", "NOT RECORDED", "Phase 02 integration tests"))
    sources = pd.read_csv("reports/source_manifest.csv")
    rows += [(artifact_path(row.file_path).as_posix(), row.sha256_checksum, "Phase 02 source-integrity test")
             for row in sources.itertuples()]
    result = pd.DataFrame(rows, columns=["path", "expected_sha256", "needed_for"])

    def status(row):
        path = Path(row.path)
        if not path.is_file():
            return "MISSING"
        if row.expected_sha256 == "NOT RECORDED":
            return "PRESENT_UNVERIFIED"
        return "VERIFIED" if digest(path) == row.expected_sha256 else "MISMATCH"

    return result.assign(status=result.apply(status, axis=1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = read(LOCK)
    unsigned = {key: value for key, value in lock.items() if key != "lock_sha256"}
    artifacts = {}
    for name, expected in lock["artifacts"].items():
        path = Path(name)
        if not path.is_file():
            artifacts[name] = "MISSING"
        else:
            actual = canonical_digest(path) if path.suffix == ".json" else digest(path)
            artifacts[name] = "VERIFIED" if actual == expected else "MISMATCH"
    phase12 = read(Path("reports/phase12/verification.json"))["aggregate_artifact_canonical_hashes"]
    figures = read(Path("reports/phase12/figure_manifest.json"))
    phase10 = read(Path("reports/phase10/verification.json"))["artifact_hashes"]
    reconciliation = pd.read_csv("reports/phase03/cleaning_reconciliation.csv")
    retained = reconciliation[reconciliation.reason.eq("retained")].set_index("year")["count"]
    entering = reconciliation.groupby("year")["count"].sum()
    schema = pd.read_csv("reports/phase03/canonical_schema.csv")
    result = {
        "lock_self_hash_valid": policy_digest(unsigned) == lock["lock_sha256"],
        "locked_source_mismatches": [name for name, expected in lock["source_hashes"].items()
                                     if canonical_digest(name) != expected],
        "locked_sources": len(lock["source_hashes"]),
        "locked_artifacts": artifacts,
        "phase12_aggregates": len(phase12),
        "phase12_aggregate_mismatches": [name for name, expected in phase12.items()
                                         if canonical_digest(name) != expected],
        "phase12_figures": len(figures),
        "phase12_figure_mismatches": [item["path"] for item in figures
                                      if digest(Path(item["path"])) != item["sha256"]],
        "phase10_artifacts": len(phase10),
        "phase10_line_ending_only_differences": sum(
            digest(artifact_path(name)) != expected and matches_digest(artifact_path(name), expected)
            for name, expected in phase10.items()),
        "phase10_content_mismatches": [name for name, expected in phase10.items()
                                       if not matches_digest(artifact_path(name), expected)],
        "retained_rows_by_year": {str(year): int(count) for year, count in retained.items()},
        "retained_rows": int(retained.sum()),
        "retention_after_eligibility": {str(year): round(float(retained[year] / entering[year]), 4)
                                        for year in retained.index},
        "model_features": int(schema.role.eq("model_feature").sum()),
    }
    (OUT / "integrity.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    files = external_files(lock)
    files.to_csv(OUT / "restoration_manifest.csv", index=False, lineterminator="\n")
    diagnostics = pd.read_csv("reports/phase11/calibration_diagnostics.csv")
    keep = (diagnostics.period.eq("2023_q4_forward")
            & diagnostics.group.isin(["overall", "borough", "property_type", "actual_price_diagnostic_only"]))
    diagnostics[keep].to_csv(OUT / "interval_methods_2023q4.csv", index=False, lineterminator="\n")
    print(json.dumps(result, indent=1))
    print(files.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
