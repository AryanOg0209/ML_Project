"""Restore data kept outside Git. Nothing is installed unless its checks pass.

python -m src.restore_data runtime casacast-mac-runtime.zip   # needed to run the app
python -m src.restore_data folds                              # needed by the Phase 08 test
python -m src.restore_data sources                            # Phase 02 tests, about 394 MB
python -m src.restore_data check
"""
import argparse
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pandas as pd

from src.config import ROOT
from src.portability import artifact_path, matches_digest

MANIFEST = ROOT / "docs/RUNTIME_DATA_MANIFEST.csv"
SPLITS = ROOT / "data/splits/phase04/verified"


def file_digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            value.update(block)
    return value.hexdigest()


def install(source, target, expected=None):
    """Copy a checked file into place without replacing a different existing file."""
    expected = expected or file_digest(source)
    if target.exists():
        if file_digest(target) == expected:
            return "already present"
        raise SystemExit(f"A different file already exists, so nothing was replaced: {target.relative_to(ROOT)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    shutil.copyfile(source, partial)
    if file_digest(partial) != expected:
        partial.unlink()
        raise SystemExit(f"Copy failed its checksum: {target.name}")
    os.replace(partial, target)
    return "installed"


def runtime(archive):
    manifest = pd.read_csv(MANIFEST).set_index("path")
    with zipfile.ZipFile(archive) as package, TemporaryDirectory() as folder:
        members = {}
        for info in package.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or ":" in name or stat.S_ISLNK(info.external_attr >> 16):
                raise SystemExit(f"Unsafe path in archive: {info.filename}")
            if name not in manifest.index:
                continue
            if name in members:
                raise SystemExit(f"Duplicate file in archive: {name}")
            if info.file_size != manifest.loc[name, "bytes"]:
                raise SystemExit(f"Wrong size: {name}")
            members[name] = info
        missing = sorted(set(manifest.index) - set(members))
        if missing:
            raise SystemExit("Files missing from archive: " + ", ".join(missing))
        staged = {}
        for name, info in members.items():
            staged[name] = Path(folder) / sha256(name.encode()).hexdigest()
            with package.open(info) as source, staged[name].open("wb") as target:
                shutil.copyfileobj(source, target, 1 << 20)
            if file_digest(staged[name]) != manifest.loc[name, "sha256"]:
                raise SystemExit(f"Wrong checksum: {name}")
        for name, source in staged.items():
            print(f"{install(source, ROOT / name, manifest.loc[name, 'sha256'])}: {name}")


def folds():
    """Rebuild the Phase 04 files from the verified manifest. Uses no 2023-2024 prices."""
    import json

    from src.phase04_split import generate_folds

    receipt = json.loads((ROOT / "reports/phase04/verification.json").read_text(encoding="utf-8-sig"))["sha256"]
    source = SPLITS / "manifest.parquet"
    if not source.is_file() or file_digest(source) != receipt["manifest.parquet"]:
        raise SystemExit("Restore the runtime data first.")
    config = json.loads((ROOT / "configs/phase04_splits.json").read_text(encoding="utf-8-sig"))
    assignments, purges = generate_folds(pd.read_parquet(source), config)
    with TemporaryDirectory() as folder:
        for name, frame in (("folds.parquet", assignments), ("fold_purges.parquet", purges)):
            path = Path(folder) / name
            frame.to_parquet(path, index=False)
            if file_digest(path) != receipt[name]:
                raise SystemExit(f"Rebuilt file does not match its checksum: {name}")
        for name in ("folds.parquet", "fold_purges.parquet"):
            print(f"{install(Path(folder) / name, SPLITS / name)}: {name}")
    print(f"{install(ROOT / 'reports/phase04/split_summary.json', SPLITS / 'summary.json')}: summary.json")
    schema = ROOT / "reports/phase03/canonical_schema.csv"
    lock = json.loads((ROOT / "reports/selection_lock.json").read_text(encoding="utf-8-sig"))
    if not matches_digest(schema, lock["canonical_schema_sha256"]):
        raise SystemExit("The feature schema does not match the model lock.")
    target = ROOT / "data/processed/nyc/phase03/verified_v1/canonical_schema.csv"
    print(f"{install(schema, target)}: canonical_schema.csv")


def sources():
    """Download the Phase 02 files and rebuild its dataset for regression tests only."""
    from src import integrate

    curl = "curl.exe" if sys.platform == "win32" else "curl"
    for row in pd.read_csv(ROOT / "reports/source_manifest.csv").itertuples():
        target = ROOT / artifact_path(row.file_path)
        if not target.exists():
            with TemporaryDirectory() as folder:
                download = Path(folder) / "download"
                # FRED rejects a browser user agent, so only the other sites receive one.
                agent = [] if "stlouisfed.org" in row.official_url else ["-A", "Mozilla/5.0"]
                subprocess.run([curl, "-sSL", "--http1.1", "--fail", "--retry", "3", "--retry-all-errors", *agent,
                                "-o", str(download), row.official_url], check=True)
                if file_digest(download) != row.sha256_checksum:
                    raise SystemExit(f"The published file has changed, so it was not installed: {target.name}")
                install(download, target, row.sha256_checksum)
        elif file_digest(target) != row.sha256_checksum:
            raise SystemExit(f"Wrong checksum: {target.relative_to(ROOT)}")
        print(f"verified: {target.relative_to(ROOT).as_posix()}", flush=True)
    integrated = ROOT / "data/processed/nyc/integrated_sales.parquet"
    if integrated.exists():
        print("already present (no original checksum): integrated_sales.parquet")
        return
    integrate.standardize_all_sales()
    integrate.standardize_macro_data()
    integrate.standardize_pluto_lots()
    integrate.run_point_in_time_integration(write_reports=False)
    print("Built integrated_sales.parquet for Phase 02 tests only. Do not use it for modelling.")


def check():
    failed = False
    for row in pd.read_csv(MANIFEST).itertuples():
        path = ROOT / row.path
        status = "MISSING" if not path.is_file() else "OK" if file_digest(path) == row.sha256 else "WRONG CHECKSUM"
        failed |= status != "OK"
        print(f"{status}: {row.path}")
    if failed:
        raise SystemExit("Runtime data is not ready.")
    print("Runtime data is ready.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("runtime").add_argument("archive", type=Path)
    for name in ("folds", "sources", "check"):
        actions.add_parser(name)
    args = parser.parse_args(argv)
    if args.action == "runtime":
        runtime(args.archive)
    else:
        {"folds": folds, "sources": sources, "check": check}[args.action]()


if __name__ == "__main__":
    main()
